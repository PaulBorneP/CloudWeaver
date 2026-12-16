"""Unit tests for flight-order default in `CurtainProbe` and `Conditioner.gather_at_index`."""
import numpy as np
import pytest
import torch

from cloudweaver.model.curtain_probe import CurtainProbe, draw_tracks

from test_sequential_batched import D, G, N, _module


def _batch(b=1):
    g = torch.Generator().manual_seed(0)
    return {
        "image": torch.randn(b, D, G, G, generator=g),
        "overpass_mask": torch.zeros(b, G, G),
    }


def test_flight_order_is_default_and_row_major_toggle():
    model = _module().eval()
    batch = _batch(1)
    # Shallow left-leaning track (dx < 0 as y increases): row-major reverses each row's run
    ys = np.array([0, 0, 1, 1, 2, 2])
    xs = np.array([5, 4, 3, 2, 1, 0])

    probe = CurtainProbe(gen_batch=2)
    assert probe.curtain_order == "flight"
    tokens, key_mask, cols = probe.encode_cond_for_tracks(model, batch, [(ys, xs)])
    feat = model.conditioner.features(batch["image"])[0]  # [D, H, W]

    assert np.array_equal(cols[0][0], ys) and np.array_equal(cols[0][1], xs)
    torch.testing.assert_close(tokens[0, : len(ys)], feat[:, ys, xs].T)
    assert key_mask[0].tolist() == [True] * len(ys) + [False] * (N - len(ys))

    # Toggling back to row_major sorts each row's run left-to-right (sawtooth order)
    rm_probe = CurtainProbe(gen_batch=2, curtain_order="row_major")
    rm_tokens, rm_mask, rm_cols = rm_probe.encode_cond_for_tracks(model, batch, [(ys, xs)])
    order = np.lexsort((xs, ys))
    assert np.array_equal(rm_cols[0][0], ys[order]) and np.array_equal(rm_cols[0][1], xs[order])
    torch.testing.assert_close(rm_tokens[0, : len(ys)], feat[:, ys[order], xs[order]].T)
    assert torch.equal(rm_mask, key_mask)


def test_draw_tracks_respects_curtain_order():
    probe_f = CurtainProbe(n_curtains=8, seed=0)
    probe_r = CurtainProbe(n_curtains=8, seed=0, curtain_order="row_major")
    tf = draw_tracks(probe_f, 0, G, G, N)
    tr = draw_tracks(probe_r, 0, G, G, N)
    # Explicit override on draw_tracks
    tr_override = draw_tracks(probe_f, 0, G, G, N, curtain_order="row_major")
    for (yf, xf), (yr, xr), (yo, xo) in zip(tf, tr, tr_override, strict=True):
        assert np.array_equal(yr, yo) and np.array_equal(xr, xo)
        # Same set of pixels per track
        assert set(zip(yf.tolist(), xf.tolist())) == set(zip(yr.tolist(), xr.tolist()))


def test_invalid_curtain_order_raises():
    with pytest.raises(ValueError, match="curtain_order"):
        CurtainProbe(curtain_order="zigzag")
