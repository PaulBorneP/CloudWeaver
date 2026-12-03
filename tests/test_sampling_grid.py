"""The FM sampler's time grid (`Module.sampling_grid`) and its final step.

The grid is uniform. The last step lands on the denoiser's prediction however short it is:
it used to divide by (1 - t) clamped at t_eps, which stopped a last interval shorter than
t_eps short of x-hat.
"""
import pytest
import torch

from test_inpainting import _context, _module


def test_grid_is_uniform():
    model = _module(steps=10)
    assert torch.equal(model.sampling_grid(), torch.linspace(0, 1, 11))


@pytest.mark.parametrize("method", ["euler", "heun"])
def test_last_step_is_the_prediction(method):
    """25 steps: a last interval of 0.04 (< t_eps = 0.05) still returns x-hat at its start."""
    torch.manual_seed(0)
    model = _module(method=method, steps=25)
    _, _, cond = _context()
    z0 = torch.randn(2, 1, *model.img_size)
    out, traj = model.generate(cond, None, z=z0, return_trajectory=True)
    m = model.null_inpainting_mask(out)
    t = torch.full((2, 1, 1, 1), 0.96)
    want = model._predict_x(traj[-2], t, cond, m, None)
    torch.testing.assert_close(out, want)
