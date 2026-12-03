"""The chord probe: a trained model swept over synthetic overpasses to build a 3D volume.

A chord is a 1-px line across the image (`random_chords`). Its tokens are selected as in
training (`Conditioner.select_tokens`, row-major) and its generated curtain is painted back on
its pixels through the `cols` pairing of `encode_cond_for_chords`. The backbone runs once per
scene; each chord only re-selects tokens.

  * `sweep_independent`: every chord on its own; overlaps averaged.
  * `sweep_sequential`: one chord at a time, each given the pixels already painted as clean
    inpainting context.
  * `sweep_sequential_batched`: the sequential sweep for B scenes at once, optionally from a
    partly painted volume (`state`).
"""
import copy
import sys
import time
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from cloudweaver.plotting.style import to_display
from cloudweaver.plotting.topview import water_path


# ------------------------------------------------------------------- chord <-> column geometry
def draw_chords(probe, seed, H, W, n_tok, painted=None):
    """One scene's chords for `sweep_sequential_batched` -> [(ys, xs)] * n_chords.

    Drawn with `seed` on a shallow copy of `probe` (thread-safe), pixels row-major, cropped to
    `n_tok`; `painted` [H, W] is passed to `random_chords`.
    """
    p = copy.copy(probe)
    p.seed = int(seed)
    chords = []
    for ys, xs in p.random_chords(H, W, painted):
        order = np.lexsort((xs, ys))[:n_tok]
        chords.append((ys[order], xs[order]))
    return chords


def context_from_volume(ys, xs, acc, hits, n_cols):
    """Clean context for one chord from the running volume -> (known [1, n_gen, L, N],
    known_mask [1, 1, 1, N], n_ctx). `acc` [n_gen, L, H, W] / `hits` [H, W]: running sum / count,
    normalized space.
    """
    n_gen, L = acc.shape[0], acc.shape[1]
    known = torch.zeros(1, n_gen, L, n_cols, device=acc.device, dtype=acc.dtype)
    kmask = torch.zeros(1, 1, 1, n_cols, device=acc.device, dtype=acc.dtype)
    seen = hits[ys, xs] > 0
    j = torch.nonzero(seen).flatten()
    if j.numel():
        known[0, :, :, j] = acc[:, :, ys[seen], xs[seen]] / hits[ys[seen], xs[seen]]
        kmask[0, 0, 0, j] = 1.0
    return known, kmask, int(j.numel())


def _progress(msg, end=False):
    # \r only redraws on a terminal: one line per update in a log
    if sys.stdout.isatty():
        print(f"\r{msg}", end="" if not end else "\n")
    else:
        print(msg)


# ------------------------------------------------------------------------------------- probe
class ChordProbe:
    """Args:
        gen_batch: curtains per `generate` call (scenes per backbone pass in the batched sweep).
        steps: ODE steps (None: the model's).
        n_chords: chords per scene.
        chord_sampler: where each chord passes (`random_chords`).
        seed: seeds the chord draw and the noise.
        channel: the channel the volume holds (None: iwc if generated, else the last).
    """

    CHORD_SAMPLERS = ("uniform", "emptiest", "parallel", "crisscross")

    def __init__(self, gen_batch=256, steps=None, n_chords=400, chord_sampler="emptiest",
                 seed=0, channel=None):
        if chord_sampler not in self.CHORD_SAMPLERS:
            raise ValueError(f"unknown chord_sampler {chord_sampler!r}; "
                             f"valid: {list(self.CHORD_SAMPLERS)}")
        self.gen_batch = gen_batch
        self.steps = steps
        self.n_chords = n_chords
        self.chord_sampler = chord_sampler
        self.seed = seed
        self.channel = channel

    def channel_name(self, model):
        names = list(model.gen_channels)
        return self.channel or ("iwc" if "iwc" in names else names[-1])

    # ---- the chords ------------------------------------------------------------------
    def random_chords(self, H, W, painted=None):
        """`n_chords` 1-px chords as ordered pixel paths [(ys, xs), ...], each pixel once.

        - ``emptiest``: through the centre of the largest hole so far (the pixel farthest from every
          chord), at a uniform random angle; the first chord is ``uniform``.
        - ``uniform``: through a uniform random point, at a uniform random angle.
        - ``parallel``: the image rows, top to bottom (``n_chords = H`` covers every pixel once).
        - ``crisscross``: row 0, column 0, row 1, column 1, ... (``n_chords = H + W`` covers every
          pixel twice).

        `painted` [H, W] marks pixels already in the volume, which ``emptiest`` avoids.
        """
        if self.chord_sampler in ("parallel", "crisscross"):
            rows = [(np.full(W, i), np.arange(W)) for i in range(H)]
            cols = [(np.arange(H), np.full(H, j)) for j in range(W)]
            lines = (rows if self.chord_sampler == "parallel" else
                     [ln for i in range(max(H, W)) for ln in (rows[i:i + 1] + cols[i:i + 1])])
            if self.n_chords > len(lines):
                raise ValueError(f"{self.chord_sampler} has {len(lines)} lines, "
                                 f"n_chords={self.n_chords}")
            return lines[:self.n_chords]
        rng = np.random.default_rng(int(self.seed))
        diag = float(np.hypot(H, W))
        t = np.arange(-diag, diag, 1.0)
        painted = (np.zeros((H, W), dtype=bool) if painted is None
                   else np.array(painted, dtype=bool))
        chords = []
        while len(chords) < self.n_chords:
            if self.chord_sampler == "emptiest" and painted.any():
                gap = distance_transform_edt(~painted)       # px to the nearest chord
                far = np.flatnonzero(gap == gap.max())
                y0, x0 = divmod(int(rng.choice(far)), W)     # integer = that pixel's centre
            else:
                x0, y0 = rng.uniform(0, W), rng.uniform(0, H)   # random point ...
            th = rng.uniform(0, np.pi)                      # ... and random direction
            xs = np.rint(x0 + t * np.cos(th)).astype(int)
            ys = np.rint(y0 + t * np.sin(th)).astype(int)
            keep = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            xs, ys = xs[keep], ys[keep]
            if xs.size == 0:                                # (can't happen: p0 is inside)
                continue
            new = np.r_[True, (np.diff(xs) != 0) | (np.diff(ys) != 0)]
            chords.append((ys[new], xs[new]))
            painted[ys, xs] = True
        return chords

    # ---- conditioning: backbone once, tokens re-selected per chord -------------------
    @torch.no_grad()
    def encode_cond_for_chords(self, model, sub_batch, chords):
        """Per-chord conditioning -> (tokens [S, n_tok, D], key masks [S, n_tok], cols).

        `cols[s] = (ys, xs)`: the pixel of each of chord s's curtain columns, row-major, cropped to
        `mask_token_len`. Every paint-back must use it.
        """
        c = model.conditioner
        L = c.mask_token_len
        feat = c.features(model.cond_input(sub_batch))  # [1, D, H, W]
        _, _, H, W = feat.shape
        dev = feat.device

        cols = []
        for ys, xs in chords:
            order = np.lexsort((xs, ys))
            cols.append((ys[order[:L]], xs[order[:L]]))
        feat = feat.flatten(2).transpose(1, 2)           # [1, H*W, D]
        masks = torch.zeros(len(chords), H, W, device=dev)
        for s, (ys, xs) in enumerate(chords):
            masks[s, torch.as_tensor(ys), torch.as_tensor(xs)] = 1.0
        chunks = [c.select_tokens(feat.expand(mb.shape[0], -1, -1), mb)
                  for mb in masks.split(self.gen_batch)]
        return (torch.cat([tok for tok, _ in chunks], 0),
                torch.cat([km for _, km in chunks], 0), cols)

    def noise(self, model, device, seed=None):
        """The sweep's seeded noise [1, n_gen, L, N], shared by every chord."""
        L, ALONG = model.img_size
        g = torch.Generator(device=device).manual_seed(int(self.seed if seed is None else seed))
        return model.noise_scale * torch.randn(1, model.out_channels, L, ALONG, generator=g,
                                               device=device)

    def prepare(self, model, sub_batch, chords=None):
        """-> (cols, tokens, key masks, z0) for one scene: its chords (drawn if None)."""
        real_mask = sub_batch["overpass_mask"][0]
        if chords is None:
            chords = self.random_chords(*real_mask.shape[-2:])
        conds, cond_masks, cols = self.encode_cond_for_chords(model, sub_batch, chords)
        return cols, conds, cond_masks, self.noise(model, real_mask.device)

    # ---- the ODE solve ---------------------------------------------------------------
    @contextmanager
    def steps_override(self, model):
        old = model.steps
        if self.steps is not None:
            model.steps = int(self.steps)
        try:
            yield
        finally:
            model.steps = old

    @torch.no_grad()
    def gen_batched(self, model, conds, cond_masks, z0):
        """Solve the ODE for a stack of token sets -> [S, n_gen, L, N] (fp32), all from the noise `z0`."""
        autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                    if z0.is_cuda else nullcontext())
        outs = []
        with self.steps_override(model), autocast:
            for lo in range(0, conds.shape[0], self.gen_batch):
                cb = conds[lo:lo + self.gen_batch]
                mb = cond_masks[lo:lo + self.gen_batch]
                # contiguous: a stride-0 batch dim would cost the compiled denoiser another graph
                zb = z0.expand(cb.shape[0], -1, -1, -1).contiguous()
                outs.append(model.generate(cb, mb, z=zb).float())
        return torch.cat(outs, 0)

    # ---- the volume ------------------------------------------------------------------
    def accumulate(self, curts, cols, shape, name):
        """[S, L, N] display-space curtains -> (vol [L, H, W], spread [H, W], hits, iwp_per_chord).

        Overlaps are averaged; `spread` is the std of the overlapping chords' IWP.
        """
        L, H, W = shape
        acc = np.zeros((L, H, W)); hits = np.zeros((H, W))
        s1 = np.zeros((H, W)); s2 = np.zeros((H, W))
        iwp_chord = []
        for s, (ys, xs) in enumerate(cols):
            col = curts[s][:, :len(xs)]
            acc[:, ys, xs] += col
            hits[ys, xs] += 1
            # [n] g m^-2 per column
            iwp = water_path(col[:, :, None], name)[:, 0]
            s1[ys, xs] += iwp
            s2[ys, xs] += iwp ** 2
            iwp_chord.append(float(np.mean(iwp)))
        obs = hits > 0
        vol = np.full((L, H, W), np.nan, dtype=np.float32)
        vol[:, obs] = (acc[:, obs] / hits[obs]).astype(np.float32)
        mean = np.divide(s1, hits, out=np.zeros_like(s1), where=obs)
        var = np.divide(s2, hits, out=np.zeros_like(s2), where=obs) - mean ** 2
        spread = np.full((H, W), np.nan)
        spread[hits > 1] = np.sqrt(np.clip(var[hits > 1], 0, None))
        return vol, spread, hits, np.asarray(iwp_chord)

    # ---- the sweeps ------------------------------------------------------------------
    @torch.no_grad()
    def sweep_independent(self, model, sub_batch):
        """Every chord generated on its own, overlaps averaged -> dict(vol [L, H, W] display space,
        NaN where unpainted, spread, hits, iwp_chord, ctx_chord, n_masks).
        """
        name = self.channel_name(model)
        cols, conds, cond_masks, z0 = self.prepare(model, sub_batch)
        ch = model.gen_channels.index(name)
        curts = self.gen_batched(model, conds, cond_masks, z0)[:, ch].cpu().numpy()
        curts = to_display(curts, name)
        L, _ = model.img_size
        H, W = sub_batch["overpass_mask"].shape[-2:]
        vol, spread, hits, iwp = self.accumulate(curts, cols, (L, H, W), name)
        return dict(vol=vol, spread=spread, hits=hits, iwp_chord=iwp,
                    ctx_chord=np.zeros(len(cols)), n_masks=len(cols))

    @torch.no_grad()
    def sweep_sequential(self, model, sub_batch, desc="", masks=None):
        """One chord at a time, each conditioned on the volume built so far -> `sweep_independent`'s
        dict + `curts` [S, L, N] (display space) and `cols`.

        `masks` [S, H, W] replaces the random draw with explicit chords, solved in that order.
        """
        name = self.channel_name(model)
        chords = (None if masks is None else
                  [np.nonzero(m) for m in (masks.cpu().numpy() if torch.is_tensor(masks)
                                          else np.asarray(masks)) > 0])
        cols, conds, cond_masks, z0 = self.prepare(model, sub_batch, chords)
        ch = model.gen_channels.index(name)
        L, ALONG = model.img_size
        H, W = sub_batch["overpass_mask"].shape[-2:]
        dev = z0.device
        acc = torch.zeros(model.out_channels, L, H, W, device=dev)
        hits_t = torch.zeros(H, W, device=dev)

        autocast_ = (torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda"
                     else nullcontext())
        curts, ctx_chord = [], []
        t0 = time.time()
        with self.steps_override(model), autocast_:
            for s, (ys_np, xs_np) in enumerate(cols):
                ys = torch.as_tensor(ys_np, device=dev); xs = torch.as_tensor(xs_np, device=dev)
                known, kmask, n_ctx = context_from_volume(ys, xs, acc, hits_t, ALONG)
                out = model.generate(conds[s:s + 1], cond_masks[s:s + 1], z=z0,
                                     known=known, known_mask=kmask).float()
                # write back everything, context columns included
                acc[:, :, ys, xs] += out[0, :, :, :len(xs)]
                hits_t[ys, xs] += 1
                curts.append(out[0, ch].cpu().numpy())
                ctx_chord.append(n_ctx)
                if s % 25 == 0:
                    _progress(f"{desc} chord {s}/{len(cols)} | ctx {n_ctx:4d} cols | "
                              f"{time.time() - t0:5.0f}s")
        _progress(f"{desc} {len(cols)} chords in {time.time() - t0:.0f}s"
                  f" ({1000 * (time.time() - t0) / len(cols):.0f} ms/chord)", end=True)
        curts = to_display(np.stack(curts), name)
        vol, spread, hits, iwp = self.accumulate(curts, cols, (L, H, W), name)
        return dict(vol=vol, spread=spread, hits=hits, iwp_chord=iwp,
                    ctx_chord=np.asarray(ctx_chord), n_masks=len(cols),
                    curts=curts, cols=cols)

    @torch.no_grad()
    def sweep_sequential_batched(self, model, batch, seeds, snapshot_at=(), on_snapshot=None,
                                 chords=None, keep_curtains=True, context=True, state=None,
                                 cond_feat=None):
        """`sweep_sequential` for B scenes at once: step s solves chord s of every scene.

        Scene b's chords and noise come from `seeds[b]`, as a per-scene sweep would draw them.
        `chords` [B][S] of (ys, xs): pre-drawn by `draw_chords` (None: drawn here).
        `context=False`: no context, overlaps averaged (`sweep_independent` on the same chords).
        `state` = {"acc": [B, H, W, n_gen, L], "hits": [B, H, W]}: start from a partly painted volume
            (normalized running sums), updated in place; `chords` must then be None.
        `cond_feat` [B, D, H, W]: backbone features computed elsewhere (the full-disk run).
        `on_snapshot(n, vol [B, L, H, W], hits)` is called after n chords, for n in `snapshot_at`.

        Returns (curts [S, B, L, N] fp16 normalized on the CPU, or None without `keep_curtains`;
        cols [B][S]; n_ctx [S, B]).
        """
        c = model.conditioner
        n_tok = c.mask_token_len
        L, ALONG = model.img_size
        ch = model.gen_channels.index(self.channel_name(model))
        masks_real = batch["overpass_mask"]
        B = masks_real.shape[0]
        H, W = masks_real.shape[-2:]
        dev = masks_real.device
        S = self.n_chords

        # per scene: chords, cols and noise, exactly as prepare / encode_cond_for_chords
        if state is not None and chords is not None:
            raise ValueError("state: chords are drawn from the painted state, pass chords=None")
        painted = ([None] * B if state is None
                   else list((state["hits"] > 0).cpu().numpy()))
        cols = (chords if chords is not None
                else [draw_chords(self, sd, H, W, n_tok, pt) for sd, pt in zip(seeds, painted)])
        if len(cols) != B or any(len(per) != S for per in cols):
            raise ValueError(f"chords: need {B} scenes x {S} chords, got "
                             f"{[len(per) for per in cols]}")
        z0 = torch.cat([self.noise(model, dev, sd) for sd in seeds])

        # every chord's pixels, zero-padded to n_tok, in one host -> device copy
        ys_np = np.zeros((S, B, n_tok), dtype=np.int64)
        xs_np = np.zeros((S, B, n_tok), dtype=np.int64)
        len_np = np.zeros((S, B), dtype=np.int64)
        for b, per in enumerate(cols):
            for s, (cy, cx) in enumerate(per):
                ys_np[s, b, :len(cy)], xs_np[s, b, :len(cx)], len_np[s, b] = cy, cx, len(cx)
        ys_all = torch.from_numpy(ys_np).to(dev)
        xs_all = torch.from_numpy(xs_np).to(dev)
        valid_all = (torch.arange(n_tok, device=dev)
                     < torch.from_numpy(len_np).to(dev)[..., None])        # [S, B, n_tok]

        if cond_feat is None:
            feats = [c.features(model.cond_input({k: v[lo:lo + self.gen_batch]
                                                   if torch.is_tensor(v) else v
                                                   for k, v in batch.items()}))
                     for lo in range(0, B, self.gen_batch)]
            cond_feat = torch.cat(feats)
        feat = cond_feat.flatten(2).transpose(1, 2)          # [B, H*W, D]

        n_gen = model.out_channels
        if state is None:
            acc = torch.zeros(B, H, W, n_gen, L, device=dev)  # pixel-major: one gather/scatter
            hits = torch.zeros(B, H, W, device=dev)
        else:
            acc, hits = state["acc"], state["hits"]
            if acc.shape != (B, H, W, n_gen, L) or hits.shape != (B, H, W):
                raise ValueError(f"state acc {tuple(acc.shape)} / hits {tuple(hits.shape)} do "
                                 f"not fit B, H, W, n_gen, L = {(B, H, W, n_gen, L)}")
        bi = torch.arange(B, device=dev)[:, None].expand(B, n_tok)
        snapshot_at = set(snapshot_at)

        autocast_ = (torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda"
                     else nullcontext())
        curts, n_ctx = [], []
        t0 = time.time()
        with self.steps_override(model), autocast_:
            for s in range(S):
                ys, xs, valid = ys_all[s], xs_all[s], valid_all[s]       # [B, n_tok]
                wt = valid.to(hits.dtype)
                # a padding slot is pixel (0, 0) with weight 0
                chord_mask = torch.zeros(B, H * W, device=dev).scatter_add_(
                    1, ys * W + xs, wt).view(B, H, W)
                tokens, key_mask = c.select_tokens(feat, chord_mask)

                h = hits[bi, ys, xs]                                     # [B, n_tok]
                seen = (h > 0) & valid if context else torch.zeros_like(valid)
                ctx = acc[bi, ys, xs] / h.clamp(min=1)[..., None, None]  # [B, n_tok, n_gen, L]
                known = torch.zeros(B, n_gen, L, ALONG, device=dev)
                kmask = torch.zeros(B, 1, 1, ALONG, device=dev)
                known[..., :n_tok] = torch.where(seen[..., None, None], ctx, 0.0).permute(0, 2, 3, 1)
                kmask[:, 0, 0, :n_tok] = seen.float()

                out = model.generate(tokens, key_mask, z=z0, known=known,
                                     known_mask=kmask).float()
                # write back everything, context columns included, as sweep_sequential does
                vals = torch.where(valid[..., None, None],
                                   out[..., :n_tok].permute(0, 3, 1, 2), 0.0)  # [B, n_tok, n_gen, L]
                acc.index_put_((bi, ys, xs), vals, accumulate=True)
                hits.index_put_((bi, ys, xs), wt, accumulate=True)
                if keep_curtains:
                    curts.append(out[:, ch, :, :n_tok].to(torch.float16))
                n_ctx.append(seen.sum(1))

                if s + 1 in snapshot_at and on_snapshot is not None:
                    vol = torch.where(hits[..., None] > 0, acc[..., ch, :] / hits.clamp(min=1)[..., None],
                                      float("nan")).permute(0, 3, 1, 2)   # [B, L, H, W]
                    on_snapshot(s + 1, vol, hits)
                if s % 25 == 0:
                    _progress(f"batch of {B}: chord {s}/{S} | mean ctx "
                              f"{float(n_ctx[-1].float().mean()):5.1f} cols | "
                              f"{time.time() - t0:5.0f}s")
        n_ctx = torch.stack(n_ctx).cpu()      # waits for the last step: the timing below is real
        _progress(f"batch of {B}: {S} chords in {time.time() - t0:.0f}s "
                  f"({1000 * (time.time() - t0) / S:.0f} ms/step)", end=True)
        return (torch.stack(curts).cpu() if keep_curtains else None), cols, n_ctx
