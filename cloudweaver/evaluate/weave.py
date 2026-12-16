"""The 3D reconstruction of a test split, read back on the real overpass and scored against it.

Per scene, two arms:
- **oracle**: one `generate` on the real overpass (the model is asked for the scored curtain),
  drawn as `cloudweaver oracle` draws it (`common.sample_batch`).
- **sweep + fill**: `--n_curtains` curtains through the scene (`CurtainProbe.sweep_sequential_batched`;
  `--independent`: no context), the volume hole-filled by each of `--fills` (nn, tv_iso,
  tv_moore, bilinear; `fills.py`) after n curtains for n in `--snapshots`, read on the track.

Member m of a scene draws its curtains, its sweep noise and its oracle noise from
`derive_seed(--seed, sample_id, m)` (`--members M`: m < M), the seed `cloudweaver oracle --seed`
gives the scene's member m, so a draw does not depend on subset, batch or rank.

Output (`--out_dir`): `track/<row>.pt` per scene (resumable, sharded `rank::world_size`),
`curtains/<row>.pt` with every curtain (not with `--no_curtains`), `plots/`, and after `--merge`
`fm_3d.pt`: the stored-space cache `score` reads, oracle as `y_hat_profile_data_list`, the fills
as `fill_profile_data_list[fill][n]`, `track_hit[n]`.

With `--last_pass_fp32`, the defaults are the paper's (3D) run (one seed of the ten that
`ensemble` combines, each after its `--merge`):
    cloudweaver weave --last_pass_fp32 --no_curtains --seed 0 --out_dir eval/weave/seed0
    ... --fills nn tv_moore bilinear                                 # Variational / Bilinear
    ... --independent                                                # Random + I
    ... --curtain_sampler parallel --independent --n_curtains 256        # Parallel + I
    ... --curtain_sampler crisscross --n_curtains 512                    # Criss-cross + S
    srun --ntasks=4 ... cloudweaver weave ... --world_size 4; cloudweaver weave --merge --out_dir <same>
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", ".env"],
    pythonpath=True,
    dotenv=True,
)

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                       # headless: this script only writes files
import matplotlib.pyplot as plt             # noqa: E402
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from cloudweaver.data.collate import channel_names_collate
from cloudweaver.data.constants import CS_VARS
from cloudweaver.evaluate.common import (SPLIT_KEYS, build_dataset, load_hardware, load_model, local_device,
                                 member_seeds, norm_spec, rank_world, sample_batch, to_stored)
from cloudweaver.evaluate.fills import BATCHED_FILLS, fill_scenes
from cloudweaver.plotting.topview import target_water_path
from cloudweaver.plotting.topview import IWP_LOG1P_RANGE, water_path
from cloudweaver.plotting.scene import draw_scene_cond
from cloudweaver.model.curtain_probe import CurtainProbe, draw_tracks
from cloudweaver.plotting.style import CMAP, bounds, to_display, to_physical



class CompiledUnderAutocast(torch.nn.Module):
    """Compiled denoiser for the autocast passes, eager for `generate`'s fp32 last pass (a graph
    compiled for that pass crashed 4-GPU H100 sweeps).
    """

    def __init__(self, denoiser):
        super().__init__()
        self.eager = denoiser
        self.compiled = torch.compile(denoiser, dynamic=False)

    def forward(self, z, *args, **kwargs):
        net = self.compiled if torch.is_autocast_enabled(z.device.type) else self.eager
        return net(z, *args, **kwargs)

    def __getattr__(self, name):        # canvas and the like
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("eager"), name)


def batch_seeds(seed, sample_ids, members):
    """Row seeds of a batch whose scenes each repeat `members` times in a row: scene-major
    `member_seeds`, one integer per row for its curtains, sweep noise and oracle noise."""
    per = member_seeds(seed, sample_ids, range(members))            # member-major
    return [per[m * len(sample_ids) + s] for s in range(len(sample_ids)) for m in range(members)]


def subset_rows(n_total, n_samples, subset_seed):
    """Seeded random subset of the split's rows, sorted so file reads stay roughly local."""
    rng = np.random.default_rng(subset_seed)
    return np.sort(rng.permutation(n_total)[:n_samples]).tolist()


def real_track(mask, raw_w):
    """Real overpass pixels in target-column order (row-major, as `select_tokens`)."""
    ys, xs = np.nonzero(mask.cpu().numpy() > 0)
    w = min(int(raw_w), len(xs))
    return ys[:w], xs[:w]


def norm_to_stored(x_norm, dtype=torch.float32):
    """[Z, A] NormalizeCloudSat space -> [A, 1, Z] stored space."""
    return to_stored(x_norm[None], dtype=dtype)


@torch.no_grad()
def oracle(model, batch, members, seed, autocast_ctx):
    """`members` generations per scene on its real overpass, `sample_batch`'s (the `oracle`
    command's) -> [B, n_gen, Z, ALONG] normalized, scene-major as `batch` (each scene `members`
    times in a row)."""
    B = len(batch["sample_id"])
    scenes = {k: (v[::members] if torch.is_tensor(v) and v.dim() and v.shape[0] == B else v)
              for k, v in batch.items()}
    x = sample_batch(model, scenes, members, members, seed, autocast_ctx)   # [M, S, ...]
    return x.transpose(0, 1).reshape(B, *x.shape[2:])


def plot_scene(path, image, mask, target_iwp, tys, txs, maps, maes, cover, row, date, fills,
               vmax=IWP_LOG1P_RANGE[1]):
    """Scene + measured track, then one column per snapshot: curtains only, then each fill."""
    snaps = sorted(maps)
    n_r, n_c = 1 + len(fills), 1 + len(snaps)
    cmap = plt.get_cmap(CMAP).copy()
    cmap.set_bad("0.85")                                  # grey = no curtain crossed the column
    fig, axes = plt.subplots(n_r, n_c, figsize=(3.2 * n_c + 0.6, 3.3 * n_r),
                             constrained_layout=True, squeeze=False)
    axes[0, 0].set_title(f"cond — {draw_scene_cond(axes[0, 0], image, mask)}", fontsize=9)

    def show(ax, iwp, title, track=True):
        im = ax.imshow(np.log10(1 + iwp.astype(np.float32)), cmap=cmap, vmin=IWP_LOG1P_RANGE[0],
                       vmax=vmax, interpolation="none")
        if track:
            ax.plot(txs, tys, "w-", lw=0.5, alpha=0.6)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        return im

    im = show(axes[1, 0], target_iwp, "CloudSat target (track only)", track=False)
    for ax in axes[2:, 0]:
        ax.axis("off")
    for j, n in enumerate(snaps, start=1):
        show(axes[0, j], maps[n]["curtains"], f"{n} curtains, {cover[n]:.0%} of columns hit")
        for i, f in enumerate(fills, start=1):
            show(axes[i, j], maps[n][f], f"{f} @{n}: track MAE {maes[n][f]:.3f} dec")
    fig.colorbar(im, ax=axes[:, -1], fraction=0.05, label="log10(1 + IWP [g m⁻²])")
    fig.suptitle(f"row {row} ({date}) — sequential curtain sweep, IWP", fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


@torch.no_grad()
def process_batch(model, probe, batch, rows, plot_rows, name, args, autocast_ctx, tracks=None):
    """-> per scene (small, big, maps) dicts.

    `batch` holds every scene `args.members` times in a row; `maps` is None unless the row is in
    `plot_rows`; `tracks` are pre-drawn tracks (None: drawn in the sweep).
    """
    ch = model.gen_channels.index(name)
    M = args.members
    B = len(rows) * M
    if "sample_id" not in batch:
        raise SystemExit("batch has no sample_id: per-scene seeding needs FDLDataset's ids")
    # oracle noise, curtain draw, sweep noise: one integer per (run seed, scene, member)
    seeds = batch_seeds(args.seed, batch["sample_id"][::M].tolist(), M)
    cloudsat_tracks = [real_track(batch["overpass_mask"][b], batch["raw_W"][b]) for b in range(B)]
    target = model.target_channels(batch)[:, ch]
    y_oracle = oracle(model, batch, M, args.seed, autocast_ctx)[:, ch]

    filled_track = [{f: {} for f in args.fills} for _ in range(B)]
    hit = [{} for _ in range(B)]
    maps = [{} if b % M == 0 and rows[b // M] in plot_rows else None for b in range(B)]

    def iwp(v):                                       # [L, H, W] normalized -> IWP g m^-2
        return water_path(to_display(v.float().cpu().numpy(), name), name).astype(np.float32)

    def on_snapshot(n, vol, hits):
        for b in range(B):
            if maps[b] is not None:
                maps[b][n] = {"curtains": iwp(vol[b])}
        for f in args.fills:
            t0 = time.time()
            filled = fill_scenes(f, vol, hits, name, args)
            for b, (ys, xs) in enumerate(cloudsat_tracks):
                ys_t, xs_t = torch.as_tensor(ys), torch.as_tensor(xs)
                filled_track[b][f][n] = norm_to_stored(filled[b][:, ys_t, xs_t])
                hit[b][n] = (hits[b][ys_t, xs_t] > 0).cpu()
                if maps[b] is not None:
                    maps[b][n][f] = iwp(filled[b])
            print(f"{f} fill at {n} curtains: {time.time() - t0:.0f}s")

    curts, cols, n_ctx = probe.sweep_sequential_batched(
        model, batch, seeds, snapshot_at=args.snapshots, on_snapshot=on_snapshot,
        tracks=tracks, keep_curtains=args.curtains, context=not args.independent)

    # one scene's members -> the stored arm: a leading member axis, none for a single member
    members = (lambda xs: xs[0]) if M == 1 else torch.stack
    results = []
    for s, row in enumerate(rows):
        b = s * M                                     # the scene's first row: member 0
        mem = range(b, b + M)
        ys_r, xs_r = cloudsat_tracks[b]
        w = len(xs_r)
        big = {
            # --no_curtains: `big` is built for the plots but not saved
            **({"curtains": [norm_to_stored(curts[s, b, :, :len(xs)].float(), dtype=torch.float16)
                             for s, (_, xs) in enumerate(cols[b])]} if curts is not None else {}),
            "curtain_ys": [torch.as_tensor(ys, dtype=torch.int16) for ys, _ in cols[b]],
            "curtain_xs": [torch.as_tensor(xs, dtype=torch.int16) for _, xs in cols[b]],
            "n_ctx": n_ctx[:, b].to(torch.int32),
            "track_ys": torch.as_tensor(ys_r, dtype=torch.int16),
            "track_xs": torch.as_tensor(xs_r, dtype=torch.int16),
            "channel": name,
            "row": row,
            "seed": seeds[b],
        }
        small = {
            "row": row,
            "sample_id": int(batch["sample_id"][b]),
            "seed": seeds[b] if M == 1 else [seeds[i] for i in mem],
            "raw_W": w,
            "oracle": members([norm_to_stored(y_oracle[i, :, :w]) for i in mem]),
            "fills": {f: {n: members([filled_track[i][f][n] for i in mem])
                          for n in args.snapshots} for f in args.fills},
            "track_hit": {n: members([hit[i][n] for i in mem]) for n in args.snapshots},
            "target": norm_to_stored(target[b, :, :w]),
            # time channels 15/16 appended by AddTimeChannels: [frac_year, frac_day]
            "meta_data": batch["image"][b, 15:17].mean(dim=(1, 2)).cpu(),
            "date": batch["date"][s] if "date" in batch else None,
        }
        results.append((small, big, maps[b]))
    return results


def mae(a, b):
    return float((a.float() - b.float()).abs().mean())


def decades(name):
    """Display units (decades for IWC) per stored unit: a stored-space MAE times this."""
    lo, hi = bounds(name)
    return hi - lo


def mae_phys_mg(a, b, name):
    """MAE of two stored-space curtains in physical units x 1000 (mg m^-3 for IWC)."""
    phys = lambda x: to_physical(x.double(), name, space="stored")        # noqa: E731
    return float(1e3 * (phys(a) - phys(b)).abs().mean())


# meta keys a resume must agree with: anything that changes what a row's files hold
RESUME_KEYS = ("curtain_sampler", "curtain_order", "seeding", "fills", "snapshots", "tv",
               "sampling", "members", "arm")


def run(args):
    rank, env_world = rank_world()
    world_size = args.world_size if args.world_size is not None else env_world
    device = local_device(args.device, rank)
    hw_name, hw = load_hardware(args.hardware, device)
    from cloudweaver.train import apply_backends
    apply_backends(hw.get("backends") or {})
    cfg, model, ckpt = load_model(args.ckpt, device,
                                  instance_overrides=OmegaConf.select(hw, "model.instance"),
                                  method=args.sampling_method, steps=args.steps)
    print(f"device {device} (rank {rank}) | hardware {hw_name}")
    if model.inpainting_prob <= 0:
        raise SystemExit("this checkpoint has no inpainting mask channel -- the sequential "
                         "weave needs a model trained with inpainting_prob > 0")

    model.last_pass_fp32 = args.last_pass_fp32
    if args.compile:
        # fp32 weights under bf16 autocast, static shapes (one recompile for a short last batch)
        model.denoiser = CompiledUnderAutocast(model.denoiser)

    names = list(model.gen_channels)
    name = args.channel or ("iwc" if "iwc" in names else names[-1])

    dataset = build_dataset(cfg, args.split)
    rows = (sorted(args.rows) if args.rows else
            subset_rows(len(dataset), args.n_samples, args.subset_seed))
    out_dir = Path(args.out_dir)
    meta = {
        "checkpoint": str(ckpt),
        "split": SPLIT_KEYS[args.split], "channel_names": [name],
        "sampling": {"method": model.method, "steps": model.steps,
                     "seed": args.seed, "n_curtains": args.n_curtains,
                     "autocast": "bf16" if device.type == "cuda" else "fp32"},
        "seeding": "derive_seed(seed, sample_id, member)",
        "members": args.members,
        "arm": "independent" if args.independent else "sequential",
        "curtain_sampler": args.curtain_sampler,
        "curtain_order": args.curtain_order,
        "fills": list(args.fills),
        "snapshots": list(args.snapshots),
        "tv": {"lambda_tv": args.tv_lambda, "lambda_l1": args.tv_l1,
               "n_iter": args.tv_iters},
        "tv_tol": args.tv_tol,              # not in "tv": that one is a RESUME_KEY
        "hardware": hw_name, "compile": args.compile, "last_pass_fp32": args.last_pass_fp32,
        # not a resume key, but switching it on resume would leave rows without curtains/
        "curtains": args.curtains,
    }
    if (out_dir / "meta.pt").exists() and any((out_dir / "track").glob("*.pt")):
        prev = torch.load(out_dir / "meta.pt", weights_only=False)
        diff = [k for k in (*RESUME_KEYS, "curtains") if prev.get(k) != meta[k]]
        if diff:
            raise SystemExit(f"{out_dir} was written with other {diff}; resuming would mix "
                             f"two settings in one cache -- use a new --out_dir")
    (out_dir / "track").mkdir(parents=True, exist_ok=True)
    if args.curtains:
        (out_dir / "curtains").mkdir(parents=True, exist_ok=True)
    if rank == 0:
        torch.save({"rows": rows, "split": args.split, "subset_seed": args.subset_seed},
                   out_dir / "subset.pt")
        torch.save(meta, out_dir / "meta.pt")
    # subset order, first scene included: fixed by the subset, whatever the rank count
    plot_rows = set(rows[::args.plot_every]) if args.plot_every > 0 else set()

    mine = [r for r in rows[rank::world_size] if not (out_dir / "track" / f"{r}.pt").exists()]
    print(f"rank {rank}/{world_size}: {len(rows[rank::world_size])} rows, "
          f"{len(mine)} left to do | channel {name} | snapshots {args.snapshots}")
    M = args.members
    scenes_per_batch = args.batch_size // M
    loader = DataLoader(dataset, batch_size=scenes_per_batch, sampler=mine, shuffle=False,
                        num_workers=args.num_workers, collate_fn=channel_names_collate)

    probe = CurtainProbe(n_curtains=args.n_curtains, gen_batch=args.batch_size,
                         curtain_sampler=args.curtain_sampler, curtain_order=args.curtain_order,
                         steps=args.steps, channel=name)
    autocast_ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
                    if device.type == "cuda" else nullcontext())

    # the next batch's curtains are drawn on threads while this one sweeps (CPU-bound)
    pool = ThreadPoolExecutor(max_workers=max(1, args.draw_threads))

    def draw_ahead(batch):
        """Submit one batch's curtain draws -> a future per row (scene x member)."""
        if "sample_id" not in batch:
            raise SystemExit("batch has no sample_id: per-scene seeding needs FDLDataset's ids")
        H, W = batch["overpass_mask"].shape[-2:]
        return [pool.submit(draw_tracks, probe, sd, H, W, model.conditioner.mask_token_len)
                for sd in batch_seeds(args.seed, batch["sample_id"].tolist(), M)]

    batches = iter(loader)
    nxt = next(batches, None)
    ahead = draw_ahead(nxt) if nxt is not None else None
    i = -1
    while nxt is not None:
        i += 1
        batch, drawing = nxt, ahead
        nxt = next(batches, None)
        ahead = draw_ahead(nxt) if nxt is not None else None
        rows = mine[i * scenes_per_batch:(i + 1) * scenes_per_batch]
        # every scene M times in a row; lists (date, channel_names) stay per scene
        batch = {k: (v.to(device, non_blocking=True).repeat_interleave(M, 0)
                     if torch.is_tensor(v) and v.dim() and v.shape[0] == len(rows)
                     else v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        t0 = time.time()
        results = process_batch(model, probe, batch, rows, plot_rows, name, args, autocast_ctx,
                                tracks=[f.result() for f in drawing])
        for b, (small, big, maps) in enumerate(results):
            if small["raw_W"] <= 0:
                continue
            row = small["row"]
            dec = {n: {f: decades(name) * mae(small["fills"][f][n], small["target"])
                       for f in args.fills} for n in args.snapshots}
            if maps is not None:
                tys, txs = big["track_ys"].numpy(), big["track_xs"].numpy()
                ch = model.gen_channels.index(name)
                b = b * M                             # tensors hold every scene M times
                target_iwp = target_water_path(model, batch, b, ch, name, small["raw_W"])
                # fraction of image columns some curtain crossed (NaN IWP = never crossed)
                cover = {n: float(np.mean(~np.isnan(maps[n]["curtains"]))) for n in maps}
                (out_dir / "plots").mkdir(exist_ok=True)
                torch.save({"maps": maps, "target": target_iwp, "track_ys": tys,
                            "track_xs": txs, "mae_dec": dec, "row": row,
                            "sample_id": small["sample_id"], "seed": small["seed"]},
                           out_dir / "plots" / f"row{row}_iwp.pt")
                plot_scene(out_dir / "plots" / f"row{row}.png", batch["image"][b],
                           batch["overpass_mask"][b], target_iwp, tys, txs, maps, dec, cover,
                           row, small["date"], args.fills)
            if args.curtains:
                torch.save(big, out_dir / "curtains" / f"{row}.pt")
            torch.save(small, out_dir / "track" / f"{row}.pt")   # last: marks the row done
            maes = " | ".join(f"@{n} " + " ".join(f"{f} {dec[n][f]:.3f}" for f in args.fills)
                              for n in args.snapshots)
            print(f"row {row}: track MAE dec: oracle "
                  f"{decades(name) * mae(small['oracle'], small['target']):.3f} | {maes}")
        print(f"batch {i}: {len(rows)} rows in {time.time() - t0:.0f}s")


def merge(args):
    out_dir = Path(args.out_dir)
    rows = torch.load(out_dir / "subset.pt")["rows"]
    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    missing = [r for r in rows if not (out_dir / "track" / f"{r}.pt").exists()]
    if missing:
        print(f"warning: {len(missing)} rows not done yet (e.g. {missing[:5]}); merging the rest")
    done = [r for r in rows if r not in set(missing)]
    per = [torch.load(out_dir / "track" / f"{r}.pt", weights_only=False) for r in done]
    write_merged(per, meta, out_dir, out_dir / "fm_3d.pt")


def write_merged(per, meta, out_dir, out):
    """Per-row track dicts -> one `.pt` cache at `out`; prints each arm's track MAE."""
    snaps = meta["snapshots"]
    name = meta["channel_names"][0]
    fills = meta["fills"]
    n_ens = meta["members"]
    oracle_list = [p["oracle"] for p in per]
    fill_lists = {f: {n: [p["fills"][f][n] for p in per] for n in snaps} for f in fills}
    track_hit = {n: [p["track_hit"][n] for p in per] for n in snaps}
    blob = {
        "y_hat_profile_data_list": oracle_list,
        "oracle_profile_data_list": oracle_list,
        "fill_profile_data_list": fill_lists,
        "track_hit": track_hit,
        "dardar_profile_data_list": [p["target"] for p in per],
        "normalization": {name: norm_spec(name)},
        "height_levels": None,
        "n_ensemble": n_ens,
        "meta_data": torch.stack([p["meta_data"] for p in per]),
        "patch_idx": torch.tensor([p["row"] for p in per]),
        "sample_ids": [p.get("sample_id") for p in per],
        "seeds": [p.get("seed") for p in per],
        "raw_W": torch.tensor([p["raw_W"] for p in per]),
        "dates": [p["date"] for p in per],
        "variables": [CS_VARS[name]["long_name"]],
        "units": [CS_VARS[name]["unit"]],
        "n_samples": len(per),
        "n_overpass": len(per),
        "curtains_dir": str(out_dir / "curtains"),
        **meta,
    }
    torch.save(blob, out)

    # every cell of every track (clear sky included); an ensemble's members join along columns
    cat = lambda xs: torch.cat(xs, dim=1 if n_ens > 1 else 0)               # noqa: E731
    tgt = torch.cat(blob["dardar_profile_data_list"])
    score = lambda pred: (f"{decades(name) * mae(pred, tgt):.3f} dec  "
                          f"{mae_phys_mg(pred, tgt, name):.2f} mg m-3")
    print(f"merged {len(per)} samples x {n_ens} member(s) -> {out}\ntrack MAE ({name}"
          f"{', member mean' if n_ens > 1 else ''}):")
    print(f"  {'oracle':>16}  {score(cat(oracle_list))}")
    for n in snaps:
        cov = cat(track_hit[n]).float().mean()
        for f in fills:
            print(f"  {f:>9} @{n:<5d} {score(cat(fill_lists[f][n]))}  "
                  f"(track hit {100 * cov:.0f}%)")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=None,
                   help="release checkpoint (default: checkpoints/cloudweaver_fdl.pt)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--split", default="test", choices=list(SPLIT_KEYS))
    p.add_argument("--n_samples", type=int, default=None,
                   help="a seeded random subset of this many scenes (default: the whole split)")
    p.add_argument("--subset_seed", type=int, default=0,
                   help="seeds the subset draw only, so it is fixed across checkpoints")
    p.add_argument("--rows", type=int, nargs="*", default=None,
                   help="weave exactly these rows of the split instead of the seeded subset (a scene's "
                        "draw depends on (seed, sample_id, member) only, so it matches its draw in any "
                        "larger run)")
    p.add_argument("--n_curtains", type=int, default=200, help="curtains swept per scene")
    p.add_argument("--curtain_sampler", default="emptiest",
                   choices=CurtainProbe.CURTAIN_SAMPLERS,
                   help="where each curtain passes: the emptiest pixel (centre of the largest hole "
                        "so far) or a uniform random point; the angle is uniform either way")
    p.add_argument("--curtain_order", default="flight",
                   choices=CurtainProbe.CURTAIN_ORDERS,
                   help="how curtain pixels map to columns: flight (along the line, default) "
                        "or row_major (legacy select_tokens scan)")
    p.add_argument("--snapshots", type=int, nargs="+", default=None,
                   help="curtain counts (<= --n_curtains) at which the running volume is filled "
                        "(every --fills method) and scored; default just --n_curtains")
    p.add_argument("--fills", nargs="+", default=["nn"], choices=BATCHED_FILLS,
                   help="hole fills run at each snapshot (see the module docstring)")
    p.add_argument("--plot_every", type=int, default=100,
                   help="IWP figure for every k-th scene of the subset, the first included "
                        "(0 = none)")
    p.add_argument("--hardware", default="auto",
                   help="configs/hardware/<name>.yaml backends; deterministic = bitwise "
                        "repeatable on one GPU")
    p.add_argument("--channel", default=None, help="swept/stored channel (default iwc)")
    p.add_argument("--steps", type=int, default=10,
                   help="ODE steps for the sweep and the oracle (the paper: 10)")
    p.add_argument("--sampling_method", default="euler", choices=["euler", "heun"])
    p.add_argument("--seed", type=int, default=0,
                   help="member m of a scene draws its oracle noise, curtains and sweep noise "
                        "from derive_seed(seed, sample_id, m): a new draw per scene, one per seed")
    p.add_argument("--tv_lambda", type=float, default=1.0)
    p.add_argument("--tv_l1", type=float, default=0.001, help="l1 weight of tv_iso / tv_moore")
    p.add_argument("--tv_iters", type=int, default=2000)
    p.add_argument("--tv_tol", type=float, default=5e-4,
                   help="TV solves stop once every scene's hole-only relative change per "
                        "iteration is below this")
    p.add_argument("--batch_size", type=int, default=32,
                   help="rows (scenes x --members) swept in lockstep: one denoiser call solves "
                        "curtain s of all of them")
    p.add_argument("--independent", action="store_true",
                   help="no curtain gets context: sweep_independent, batched (same curtains and "
                        "noise as the sequential sweep)")
    p.add_argument("--members", type=int, default=1,
                   help="ensemble members per scene, each its own curtains and noise "
                        "(derive_seed(seed, sample_id, member)); must divide --batch_size")
    p.add_argument("--tv_batch", type=int, default=8,
                   help="scenes per TV-L1 solve; 1 = the exact per-scene fill")
    p.add_argument("--no_compile", dest="compile", action="store_false",
                   help="eager denoiser and TV-L1 (compile costs ~1-2 min up front)")
    p.add_argument("--last_pass_fp32", action="store_true",
                   help="generate's last pass in fp32 (Module.last_pass_fp32): clear sky exact, "
                        "~18 %% slower, twice the memory; as in the paper. Give it its own --out_dir")
    p.add_argument("--no_curtains", dest="curtains", action="store_false",
                   help="don't write curtains/<row>.pt (every curtain's curtain: ~8.6 MB per scene "
                        "at 250 curtains, 181 GB over the test split); track/ and plots/ are "
                        "unchanged, but `cloudweaver volumes` needs curtains/")
    p.add_argument("--draw_threads", type=int, default=8,
                   help="threads drawing the next batch's curtains while this one sweeps")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--world_size", type=int, default=None,
                   help="default SLURM_NTASKS/WORLD_SIZE, else 1")
    p.add_argument("--merge", action="store_true",
                   help="skip generation; gather track/*.pt into <out_dir>/fm_3d.pt")
    args = p.parse_args()
    args.snapshots = sorted(set(args.snapshots or [args.n_curtains]))
    if args.snapshots[-1] > args.n_curtains:
        p.error(f"--snapshots {args.snapshots} past --n_curtains {args.n_curtains}")
    if args.members < 1 or args.batch_size % args.members:
        p.error(f"--members {args.members} must divide --batch_size {args.batch_size}")
    if args.members > 1 and args.curtains and not args.merge:
        p.error("--members > 1 writes no curtains/: pass --no_curtains")
    merge(args) if args.merge else run(args)


if __name__ == "__main__":
    main()
