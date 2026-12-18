"""cloudweaver.evaluate.score: the closed forms against brute force, and one tiny cache end to end."""
import itertools

import pytest
import torch

from cloudweaver.evaluate import score
from cloudweaver.model.metrics import window_starts


def test_window_starts_cover_without_padding():
    assert window_starts(240, 240, 120) == [0]
    assert window_starts(293, 240, 120) == [0, 53]            # last window flush right
    assert window_starts(404, 240, 120) == [0, 120, 164]
    assert window_starts(100, 240, 120) == [0]                # shorter than a window: itself
    assert window_starts(404, 416, 416) == [0]                # window = the canvas: the whole curtain


@pytest.mark.parametrize("n", [1, 2, 5])
def test_fair_crps_brute_force(n):
    g = torch.Generator().manual_seed(n)
    x, y = torch.rand(n, 7, generator=g, dtype=torch.float64), torch.rand(7, generator=g, dtype=torch.float64)
    pair = sum((x[i] - x[j]).abs() for i, j in itertools.product(range(n), repeat=2))
    ref = (x - y).abs().mean(0) - (pair / (2 * n * (n - 1)) if n > 1 else 0)
    torch.testing.assert_close(score.fair_crps(x, y), ref)


def test_median_even_and_odd():
    x = torch.tensor([[4.0], [1.0], [3.0], [2.0]])
    assert score.median(x).item() == 2.5
    assert score.median(x[:3]).item() == 3.0


def test_column_geometry():
    alt = torch.tensor([2.0, 1.0, 0.0])                       # level 0 at the top, 1 km apart here
    mask = torch.tensor([[False, True, False], [False, False, False], [True, False, True]])
    cloudy, g = score.column_geometry(mask, alt)
    assert cloudy.tolist() == [True, False, True]
    h = score.LEVEL_M / 2000
    torch.testing.assert_close(g["cth"], torch.tensor([1 + h, 0, 2 + h]))
    torch.testing.assert_close(g["cbh"], torch.tensor([1 - h, 0, -h]))
    torch.testing.assert_close(g["width"], g["cth"] - g["cbh"])


def _mmd2_unbiased(fx, fy):
    k = lambda a, b: (a @ b.T / a.shape[1] + 1) ** 3          # noqa: E731
    n, m = len(fx), len(fy)
    kxx, kyy = k(fx, fx), k(fy, fy)
    return ((kxx.sum() - kxx.trace()) / (n * (n - 1)) + (kyy.sum() - kyy.trace()) / (m * (m - 1))
            - 2 * k(fx, fy).mean())


def test_kid_full_and_bootstrap_weights():
    g = torch.Generator().manual_seed(0)
    fx, fy = torch.randn(30, 8, generator=g, dtype=torch.float64), torch.randn(30, 8, generator=g, dtype=torch.float64)
    W = {"b": torch.zeros(30, 2, dtype=torch.float64, device=score.DEV)}
    W["b"][:, 0] = 1                                          # weights all one: the full statistic
    W["b"][:10, 1] = 3                                        # 10 scenes drawn 3 times each
    full, boot = score.kid(fx, fy, W)
    # the kernel is taken from fp32 products (as the paper's): fp32-level agreement
    assert full == pytest.approx(1e3 * _mmd2_unbiased(fx, fy).item(), rel=1e-4, abs=1e-3)
    assert boot["b"][0].item() == pytest.approx(full, rel=1e-9, abs=1e-9)
    # a scene drawn k times: its k copies pair with every other copy but never with themselves
    idx = torch.arange(10).repeat_interleave(3)
    kk = lambda a, b: (a @ b.T / a.shape[1] + 1) ** 3          # noqa: E731
    same = idx[:, None] == idx[None, :]
    rx, ry = fx[idx], fy[idx]
    xx = kk(rx, rx)[~same].sum() / (~same).sum()
    yy = kk(ry, ry)[~same].sum() / (~same).sum()
    assert boot["b"][1].item() == pytest.approx(1e3 * (xx + yy - 2 * kk(rx, ry).mean()).item(), rel=1e-4, abs=1e-3)


def test_boot_weights_are_multinomial():
    W = score.boot_weights(50, 7, 0, "cpu")
    assert W.shape == (50, 7) and (W.sum(0) == 50).all()
    assert torch.equal(W, score.boot_weights(50, 7, 0, "cpu"))


def _cache(path, n=6, members=4, A=(30, 25, 40, 30, 28, 33)):
    g = torch.Generator().manual_seed(0)
    pred, tgt = [], []
    for a in A[:n]:
        t = torch.rand(a, 1, 80, generator=g) * (torch.rand(a, 1, 80, generator=g) > 0.7)
        pred.append((t[None] + 0.05 * torch.randn(members, a, 1, 80, generator=g)).clamp(0, 1).half())
        tgt.append(t.half())
    torch.save(dict(y_hat_profile_data_list=pred, dardar_profile_data_list=tgt, channel_names=["iwc"],
                    n_ensemble=members, patch_idx=torch.arange(n), normalization={"iwc": dict(
                        type="minmax_log", lo=1e-5, hi=10.0)},
                    dates=[f"2010-01-0{1 + i // 2} 12:00:00" for i in range(n)]), path)


def test_scene_and_table_end_to_end(tmp_path):
    _cache(tmp_path / "c.pt")
    out = score.scene(tmp_path / "c.pt", "m", tmp_path, members=3, kid=False)
    assert out["members"] == 3 and out["rank"].shape == (6, 4)
    assert out["rank"].sum().item() == out["n"].sum().item()          # one rank per cell
    c = score.load_cache(tmp_path / "c.pt", members=3)
    x = torch.cat([score.to_iwc(p.double()).mean(0).flatten() for p in c["pred"]])
    y = torch.cat([score.to_iwc(t.double()).flatten() for t in c["target"]])
    assert abs(out["sq"].sum().item() - ((x - y) ** 2).sum().item()) < 1e-9
    cells, pairs = score.table(["m"], tmp_path, tmp_path, boot=20)
    rmse = cells.query("metric == 'RMSE'")["value"].item()
    assert abs(rmse - score.MG * ((x - y) ** 2).mean().sqrt().item()) < 1e-9
    assert (tmp_path / "rank.csv").exists()


def _k(a, b):  # the KID kernel, in float64
    return (a @ b.T / a.shape[1] + 1) ** 3


def test_grouped_kid_brute_force():
    g = torch.Generator().manual_seed(0)
    n, t = 7, 4                                               # 7 scenes of 4 tiles
    X, Y = torch.randn(n * t, 6, generator=g), torch.randn(n * t, 6, generator=g) + 0.3
    sid = torch.arange(n).repeat_interleave(t)
    W = torch.zeros(n, 1, dtype=torch.float64, device=score.DEV)
    W[[0, 0, 2, 5, 6, 6, 6], 0] = torch.tensor([1.0, 1, 1, 1, 1, 1, 1], dtype=torch.float64, device=score.DEV)
    W[0, 0], W[6, 0] = 2, 3                                   # scene 0 twice, 6 three times, 2 and 5 once
    full, boot = score.grouped_kid(X, Y, sid, n, {"b": W})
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
