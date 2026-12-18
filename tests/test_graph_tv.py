"""The fused graph-TV Chambolle-Pock step (`_make_cp_step`, what `compile=True` compiles)
against the in-place reference iteration, run eagerly so the test stays fast on CPU."""
import pyrootutils

pyrootutils.setup_root(__file__, indicator=[".git"], pythonpath=True)

import numpy as np
import pytest
import torch

from cloudweaver.utils import graph_tv as gtv


@pytest.mark.parametrize("hood", ["von_neumann", "moore"])
@pytest.mark.parametrize("l1_ref", [False, True])
def test_fused_step_matches_reference(hood, l1_ref):
    torch.manual_seed(0)
    off, w = gtv.neighbourhood(hood)
    w = [float(v) for v in w]
    shape = (2, 5, 7, 6)
    obs = torch.randn(shape, dtype=torch.float64)
    mask = torch.broadcast_to(torch.rand(2, 1, 7, 6) > 0.6, shape)
    ref = torch.randn(shape, dtype=torch.float64) if l1_ref else None
    sigma = tau = 0.99 / gtv.op_norm(off, np.asarray(w))
    pairs = [gtv._pair(o, shape) for o in off]
    step = gtv._make_cp_step(off, w, shape)

    x = torch.where(mask, obs, 0.0)
    xa, xba, pa = x.clone(), x.clone(), [torch.zeros_like(obs[b]) for _, b in pairs]
    xb, xbb, pb = x.clone(), x.clone(), [torch.zeros_like(obs[b]) for _, b in pairs]
    for _ in range(20):
        xa, xba = gtv._eager_cp_iter(xa, xba, pa, pairs, w, obs, mask, sigma, tau, 1.0, 0.05,
                                     ref)
        xb, xbb, pb = step(xb, xbb, pb, obs, mask, sigma, tau, 1.0, 0.05, ref)
    torch.testing.assert_close(xb, xa, rtol=0, atol=1e-12)
    for a, b in zip(pa, pb):
        torch.testing.assert_close(b, a, rtol=0, atol=1e-12)
