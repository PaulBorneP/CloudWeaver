"""`Plot3DIntegratedCallback`'s `sweep` switch: which sweep it runs, and that it runs its
`ChordProbe`'s own sweep on the callback's chords / noise."""
import types

import numpy as np
import pytest
import torch

from cloudweaver.callbacks.plotting_3d import Plot3DIntegratedCallback
from cloudweaver.model.chord_probe import ChordProbe

from test_sequential_batched import D, G, L, N, _module


@pytest.mark.parametrize("sweep,prob,expected", [
    ("auto", 0.5, True), ("auto", 0.0, False),
    ("independent", 0.5, False), ("sequential", 0.5, True),
])
def test_dispatch(sweep, prob, expected):
    cb = Plot3DIntegratedCallback(sample_id=0, stages=(), sweep=sweep)
    assert cb.is_sequential(types.SimpleNamespace(inpainting_prob=prob)) is expected


def test_unknown_sweep_raises():
    with pytest.raises(ValueError):
        Plot3DIntegratedCallback(sample_id=0, sweep="batched")


@pytest.mark.parametrize("sweep", ["sequential", "independent"])
def test_sweep_matches_probe(sweep):
    torch.manual_seed(0)
    model = _module()
    sub = {
        "image": torch.randn(1, D, G, G),
        "overpass_mask": torch.zeros(1, G, G),
        "raw_W": torch.full((1,), N),
        "target": torch.zeros(1, 1, L, N),
        "channel_names": ["iwc"],
    }
    kw = dict(n_chords=5, seed=3, gen_batch=4)
    out = Plot3DIntegratedCallback(sample_id=0, stages=(), sweep=sweep, **kw).sweep_volume(
        model, sub)
    probe = ChordProbe(channel="iwc", **kw)
    ref = (probe.sweep_sequential(model, sub) if sweep == "sequential"
           else probe.sweep_independent(model, sub))
    assert out["n_masks"] == 5
    np.testing.assert_array_equal(out["hits"], ref["hits"])
    np.testing.assert_array_equal(out["vol"], ref["vol"])
    # chords cross, so a sequential sweep must have handed some chord context
    assert (ref["ctx_chord"].sum() > 0) == (sweep == "sequential")
