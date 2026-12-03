"""cloudweaver.render: the p-KID's scene-grouped statistic and the tile cut (RTTOV itself is not a dependency)."""
import numpy as np
import pytest
import torch

pytest.importorskip("pyproj")
from cloudweaver.evaluate import score  # noqa: E402
from cloudweaver.render import pkid  # noqa: E402


def _k(a, b):
    return (a @ b.T / a.shape[1] + 1) ** 3


def test_grouped_kid_brute_force():
    g = torch.Generator().manual_seed(0)
    n, t = 7, 4                                               # 7 scenes of 4 tiles
    X, Y = torch.randn(n * t, 6, generator=g), torch.randn(n * t, 6, generator=g) + 0.3
    sid = torch.arange(n).repeat_interleave(t)
    W = torch.zeros(n, 1, dtype=torch.float64, device=pkid.DEV)
    W[[0, 0, 2, 5, 6, 6, 6], 0] = torch.tensor([1.0, 1, 1, 1, 1, 1, 1], dtype=torch.float64, device=pkid.DEV)
    W[0, 0], W[6, 0] = 2, 3                                   # scene 0 twice, 6 three times, 2 and 5 once
    full, boot = pkid.grouped_kid(X, Y, sid, n, {"b": W})
    Xd, Yd = X.double(), Y.double()
    same = torch.eye(n * t, dtype=torch.bool)
    ref = (_k(Xd, Xd)[~same].mean() + _k(Yd, Yd)[~same].mean() - 2 * _k(Xd, Yd).mean()).item()
    assert full == pytest.approx(1e3 * ref, rel=1e-4, abs=1e-3)
    # the draw, by copying the tiles of each scene k times: a tile never pairs with its own copies
    idx = torch.cat([torch.arange(s * t, (s + 1) * t).repeat(int(W[s, 0])) for s in range(n)])
    tile = idx[:, None] == idx[None, :]
    Xb, Yb = Xd[idx], Yd[idx]
    ref_b = (_k(Xb, Xb)[~tile].sum() / (~tile).sum() + _k(Yb, Yb)[~tile].sum() / (~tile).sum()
             - 2 * _k(Xb, Yb).mean()).item()
    assert boot["b"][0].item() == pytest.approx(1e3 * ref_b, rel=1e-4, abs=1e-3)


def test_one_tile_per_scene_is_the_curtain_kid():
    g = torch.Generator().manual_seed(1)
    X, Y = torch.randn(40, 8, generator=g), torch.randn(40, 8, generator=g)
    W = {"day": score.boot_weights(40, 5, 1, pkid.DEV)}
    full, boot = pkid.grouped_kid(X, Y, torch.arange(40), 40, W)
    full_s, boot_s = score.kid(X.double(), Y.double(), W)
    # the same statistic; fp32 kernel products summed in other blocks: fp32-level agreement
    assert full == pytest.approx(full_s, rel=1e-5)
    torch.testing.assert_close(boot["day"], boot_s["day"], rtol=1e-5, atol=1e-5)


def test_to_uint8_tiles():
    bt = np.linspace(200, 260, 256 * 256).reshape(256, 256)
    x = pkid.to_uint8(bt, 8)
    assert x.shape == (64, 3, 32, 32) and x.dtype == np.uint8
    assert x[0, 0, 0, 0] == 255 and x[-1, 0, -1, -1] == 0     # cold = white, warm = black
    np.testing.assert_array_equal(x[:, 0], x[:, 2])
