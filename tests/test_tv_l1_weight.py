"""`tv_l1_l2_3d`'s per-voxel L1 weight (`l1_weight`, the cloud-probe prior): it reduces to the
uniform solve at weight 1 and to lambda_l1 = 0 at weight 0, and it only shrinks where it is set.
Also its hard constraint (`weight=inf`): the observed voxels come back exactly, and under
`tv="bk"` it is `graph_tv_l1_inpaint_3d`'s Moore / BK solve. And a per-voxel fidelity `weight`:
a constant tensor is the scalar solve, and 0 on an observed column makes it a hole."""
import pyrootutils

pyrootutils.setup_root(__file__, indicator=[".git"], pythonpath=True)

import math

import pytest
import torch

from cloudweaver.utils.graph_tv import graph_tv_l1_inpaint_3d, neighbourhood, tv_l1_l2_3d

KW = dict(lambda_tv=0.3, n_iter=300, tol=None)


def _problem():
    torch.manual_seed(0)
    L, H, W = 6, 9, 8
    obs = torch.rand(L, H, W, dtype=torch.float64) * 3
    mask = torch.rand(H, W) > 0.5
    return obs, mask


@pytest.mark.parametrize("weight", [1.0, math.inf])
@pytest.mark.parametrize("tv", ["iso", "bk"])
def test_ones_is_uniform_and_zeros_is_no_l1(tv, weight):
    obs, mask = _problem()
    kw = dict(tv=tv, weight=weight, **KW)
    uniform, _ = tv_l1_l2_3d(obs, mask, lambda_l1=0.5, **kw)
    ones, _ = tv_l1_l2_3d(obs, mask, lambda_l1=0.5, l1_weight=torch.ones(mask.shape), **kw)
    no_l1, _ = tv_l1_l2_3d(obs, mask, lambda_l1=0.0, **kw)
    zeros, _ = tv_l1_l2_3d(obs, mask, lambda_l1=0.5, l1_weight=torch.zeros(mask.shape), **kw)
    torch.testing.assert_close(ones, uniform)
    torch.testing.assert_close(zeros, no_l1)


def test_weight_shrinks_only_where_set():
    obs, mask = _problem()
    w = torch.zeros(mask.shape)
    w[:, : mask.shape[1] // 2] = 1.0                       # L1 on the left half of the columns
    base, _ = tv_l1_l2_3d(obs, mask, lambda_l1=0.0, weight=1.0, **KW)
    weighted, _ = tv_l1_l2_3d(obs, mask, lambda_l1=2.0, weight=1.0, l1_weight=w, **KW)
    left, right = slice(None, mask.shape[1] // 2), slice(mask.shape[1] // 2, None)
    assert weighted[..., left].sum() < 0.9 * base[..., left].sum()
    # TV couples the halves, so the right moves a little, but much less than the left
    assert (base - weighted)[..., right].abs().mean() < 0.5 * (base - weighted)[..., left].abs().mean()


def test_rejects_negative_weight():
    obs, mask = _problem()
    with pytest.raises(ValueError, match="l1_weight"):
        tv_l1_l2_3d(obs, mask, lambda_l1=0.5, weight=1.0, l1_weight=-torch.ones(mask.shape), **KW)


@pytest.mark.parametrize("tv", ["iso", "bk"])
def test_hard_pins_observed(tv):
    obs, mask = _problem()
    init = torch.zeros_like(obs)                           # an init off the data is overwritten too
    for kw in (dict(), dict(init=init)):
        x, _ = tv_l1_l2_3d(obs, mask, lambda_l1=0.5, weight=math.inf, tv=tv,
                           l1_weight=torch.rand(mask.shape), **kw, **KW)
        assert torch.equal(x[:, mask], obs[:, mask])


def test_hard_bk_is_graph_tv():
    obs, mask = _problem()
    off, w = neighbourhood("moore", "bk")
    ours, _ = tv_l1_l2_3d(obs, mask, lambda_l1=0.5, weight=math.inf, tv="bk", **KW)
    ref, _ = graph_tv_l1_inpaint_3d(obs, mask, off, w, lambda_tv=KW["lambda_tv"], lambda_l1=0.5,
                                    n_iter=KW["n_iter"], tol=None)
    torch.testing.assert_close(ours, ref)


@pytest.mark.parametrize("tv", ["iso", "bk"])
def test_tensor_weight(tv):
    obs, mask = _problem()
    kw = dict(lambda_l1=0.5, tv=tv, **KW)
    scalar, _ = tv_l1_l2_3d(obs, mask, weight=3.0, **kw)
    const, _ = tv_l1_l2_3d(obs, mask, weight=torch.full(mask.shape, 3.0), **kw)
    torch.testing.assert_close(const, scalar)
    # weight 0 on half the observed columns = those columns unobserved (same start)
    freed = mask & (torch.rand(mask.shape) > 0.5)
    w = torch.where(freed, 0.0, 3.0)
    init = torch.full_like(obs, 1.0)
    zero_w, _ = tv_l1_l2_3d(obs, mask, weight=w, init=init, **kw)
    unobs, _ = tv_l1_l2_3d(obs, mask & ~freed, weight=3.0, init=init, **kw)
    torch.testing.assert_close(zero_w, unobs)


def test_rejects_negative_tensor_weight():
    obs, mask = _problem()
    with pytest.raises(ValueError, match="per-voxel weight"):
        tv_l1_l2_3d(obs, mask, lambda_l1=0.5, weight=-torch.ones(mask.shape), **KW)
