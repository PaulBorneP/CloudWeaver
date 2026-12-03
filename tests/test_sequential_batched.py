"""`ChordProbe.sweep_sequential_batched` against the per-scene `sweep_sequential`.

The batched sweep advances several scenes in lockstep, one denoiser call per chord step.
Each scene has to see exactly what a lone `sweep_sequential` with `seed = seeds[b]` would:
the same chords in the same row-major column order, the same noise, and the same context
read back out of *its own* volume. A mixed-up index in the gather or the scatter would still
produce plausible curtains, so this compares the two numerically.
"""
import numpy as np
import torch

from cloudweaver.model.chord_probe import ChordProbe
from cloudweaver.plotting.style import to_display

from conftest import identity_conditioner, tiny_module

D, L, N, G = 16, 8, 16, 8     # token dim, levels, along-track canvas, image grid


def _module():
    return tiny_module(identity_conditioner(embed_dim=D, grid=G, mask_token_len=N),
                       levels=L, width=N, sampling_method="euler",
                       num_sampling_steps=3).eval()


def test_batched_matches_per_scene():
    torch.manual_seed(0)
    model = _module()
    B, S, seeds = 3, 6, [11, 22, 33]
    batch = {
        "image": torch.randn(B, D, G, G),
        "overpass_mask": torch.zeros(B, G, G),
        "raw_W": torch.full((B,), N),
        "target": torch.zeros(B, 1, L, N),
        "channel_names": ["iwc"],
    }
    probe = ChordProbe(n_chords=S, gen_batch=2, channel="iwc")

    snaps = {}
    curts, cols, n_ctx = probe.sweep_sequential_batched(
        model, batch, seeds, snapshot_at=(S,),
        on_snapshot=lambda n, vol, hits: snaps.update({n: (vol.clone(), hits.clone())}))
    assert curts.shape == (S, B, L, N)
    assert int(n_ctx.sum()) > 0, "no chord ever crossed an earlier one -- test is vacuous"

    for b in range(B):
        probe.seed = seeds[b]
        sub = {k: (v[b:b + 1] if torch.is_tensor(v) else v) for k, v in batch.items()}
        ref = probe.sweep_sequential(model, sub)
        ref_cols = probe.prepare(model, sub)[0]
        for (ys, xs), (ys_r, xs_r) in zip(cols[b], ref_cols, strict=True):
            assert np.array_equal(ys, ys_r) and np.array_equal(xs, xs_r)
        np.testing.assert_array_equal(n_ctx[:, b].numpy(), ref["ctx_chord"])
        # the reference only keeps the volume (display space): it is the running mean of
        # every curtain, so it pins the curtains wherever they landed
        vol, hits = snaps[S]
        np.testing.assert_array_equal(hits[b].numpy(), ref["hits"])
        np.testing.assert_allclose(to_display(vol[b].numpy(), "iwc"), ref["vol"],
                                   atol=1e-4, equal_nan=True)


def test_predrawn_chords_and_no_curtains_match():
    """Chords drawn ahead on threads sharing one probe (as `evaluate_fm_3d.py` does) and
    `keep_curtains=False` must leave the sweep exactly as the default path draws it."""
    from concurrent.futures import ThreadPoolExecutor

    from cloudweaver.model.chord_probe import draw_chords

    torch.manual_seed(0)
    model = _module()
    B, S, seeds = 3, 6, [11, 22, 33]
    batch = {"image": torch.randn(B, D, G, G), "overpass_mask": torch.zeros(B, G, G)}
    probe = ChordProbe(n_chords=S, gen_batch=2, channel="iwc")

    def run(**kw):
        snaps = {}
        out = probe.sweep_sequential_batched(
            model, batch, seeds, snapshot_at=(S,),
            on_snapshot=lambda n, vol, hits: snaps.update({n: (vol.clone(), hits.clone())}),
            **kw)
        return out, snaps[S]

    (curts, cols, n_ctx), (vol, hits) = run()
    seed_before = probe.seed
    with ThreadPoolExecutor(3) as ex:
        chords = list(ex.map(lambda sd: draw_chords(probe, sd, G, G, N), seeds))
    assert probe.seed == seed_before, "draw_chords must not touch the shared probe"
    (curts2, cols2, n_ctx2), (vol2, hits2) = run(chords=chords, keep_curtains=False)

    assert curts2 is None
    for per, per2 in zip(cols, cols2, strict=True):
        for (ys, xs), (ys2, xs2) in zip(per, per2, strict=True):
            assert np.array_equal(ys, ys2) and np.array_equal(xs, xs2)
    assert torch.equal(n_ctx, n_ctx2)
    assert torch.equal(hits, hits2)
    assert torch.equal(torch.nan_to_num(vol, nan=-9.0), torch.nan_to_num(vol2, nan=-9.0))


def test_no_context_matches_independent():
    """`context=False` is `sweep_independent`, batched: same chords and z0, no context, the
    overlapping chords averaged."""
    torch.manual_seed(0)
    model = _module()
    B, S, seeds = 3, 6, [11, 22, 33]
    batch = {"image": torch.randn(B, D, G, G), "overpass_mask": torch.zeros(B, G, G)}
    probe = ChordProbe(n_chords=S, gen_batch=2, channel="iwc")
    snaps = {}
    _, _, n_ctx = probe.sweep_sequential_batched(
        model, batch, seeds, snapshot_at=(S,), context=False,
        on_snapshot=lambda n, vol, hits: snaps.update({n: (vol.clone(), hits.clone())}))
    assert int(n_ctx.sum()) == 0
    vol, hits = snaps[S]
    assert int(hits.max()) > 1, "no two chords overlap -- the averaging is untested"
    for b in range(B):
        probe.seed = seeds[b]
        ref = probe.sweep_independent(model, {k: v[b:b + 1] for k, v in batch.items()})
        np.testing.assert_array_equal(hits[b].numpy(), ref["hits"])
        np.testing.assert_allclose(to_display(vol[b].numpy(), "iwc"), ref["vol"],
                                   atol=1e-4, equal_nan=True)


def test_no_context_chords_do_not_see_each_other():
    """Without context a chord's curtain is a function of its own tokens and the scene's z0
    alone: reversing the chord order (so every chord follows different ones) leaves each
    chord's curtain unchanged, while with context it does not."""
    from cloudweaver.model.chord_probe import draw_chords

    torch.manual_seed(0)
    model = _module()
    B, S, seeds = 3, 6, [11, 22, 33]
    batch = {"image": torch.randn(B, D, G, G), "overpass_mask": torch.zeros(B, G, G)}
    probe = ChordProbe(n_chords=S, gen_batch=2, channel="iwc")
    chords = [draw_chords(probe, sd, G, G, N) for sd in seeds]
    rev = [per[::-1] for per in chords]

    def curts(chs, context):
        return probe.sweep_sequential_batched(model, batch, seeds, chords=chs,
                                              context=context)[0].float()

    fwd, bwd = curts(chords, False), curts(rev, False)
    torch.testing.assert_close(fwd, bwd.flip(0), atol=1e-5, rtol=0)
    fwd, bwd = curts(chords, True), curts(rev, True)
    assert (fwd - bwd.flip(0)).abs().max() > 1e-3, "context changes nothing -- test is vacuous"
