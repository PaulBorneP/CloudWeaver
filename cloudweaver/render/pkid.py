"""p-KID: KID of the 6.2 um renders against the observed band, on 32 px tiles (the ablation's
"Render" column).

    cloudweaver pkid features --renders <render --out> --feat <dir>     # 1 GPU
    cloudweaver pkid table --feat <dir>

features: for every scene carrying `obs` and all `ren_<source>`, each 256 px image cut into
crops x crops tiles, drawn in the figures' grey scale (`WV_RANGE_K`, cold = white) and encoded by
torch-fidelity's Inception (2048-d) -> <feat>/<key>_c<crops>.pt.

table: KID x 1000 of each source's tiles against the observed tiles (unbiased MMD^2, cubic
kernel), with SEs from 2000 bootstrap draws over test days and over scenes, a scene's tiles
resampled together. It needs only scene-aggregated kernel sums S[a, b], self terms D[a] and tile
counts c[a]; under scene weights w:

    MMD^2_w = (w'Sxx w - sum w^2 Dx) / ((w.c)^2 - w^2.c) + (same for y) - 2 w'Sxy w / (w.c)^2
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cloudweaver.evaluate.score import boot_weights
from cloudweaver.plotting.scene import WV_RANGE_K
from cloudweaver.render.batch import SOURCES
from cloudweaver.render.geometry import fdl_dir

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_uint8(bt, crops):
    """6.2 um BT [K] [H, W] -> uint8 [crops^2, 3, h, w], the scene figures' grey scale."""
    lo, hi = WV_RANGE_K
    g = 1.0 - np.clip((bt - lo) / (hi - lo), 0, 1)               # cold = white
    h, w = g.shape[0] // crops, g.shape[1] // crops
    tiles = [g[i * h:(i + 1) * h, j * w:(j + 1) * w] for i in range(crops) for j in range(crops)]
    x = (np.stack(tiles) * 255).round().astype(np.uint8)
    return np.repeat(x[:, None], 3, axis=1)


@torch.no_grad()
def features(renders, feat, crops=(8,), sources=tuple(SOURCES)):
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    net = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).to(DEV).eval()
    feat = Path(feat)
    feat.mkdir(parents=True, exist_ok=True)
    names = ["obs"] + [f"ren_{s}" for s in sources]
    files = []
    for f in sorted(Path(renders).glob("[0-9]*.npz")):
        with np.load(f) as z:
            if all(k in z.files for k in names):
                files.append(f)
    print(f"{len(files)} scenes carry {names}", flush=True)
    (feat / "scenes.txt").write_text("\n".join(f.stem for f in files))
    acc = {(k, c): [] for k in names for c in crops}
    buf = {(k, c): [] for k in names for c in crops}

    def flush(key):
        x = torch.from_numpy(np.concatenate(buf[key])).to(DEV)
        for i in range(0, len(x), 512):
            acc[key].append(net(x[i:i + 512])[0].half().cpu())
        buf[key].clear()

    for n, f in enumerate(files):
        with np.load(f) as z:
            for k in names:
                bt = np.asarray(z[k], np.float64)
                for c in crops:
                    buf[(k, c)].append(to_uint8(bt, c))
        if (n + 1) % 64 == 0 or n + 1 == len(files):
            for key in buf:
                flush(key)
            if (n + 1) % 1024 == 0:
                print(f"{n + 1} scenes", flush=True)
    for (k, c), v in acc.items():
        torch.save(torch.cat(v), feat / f"{k}_c{c}.pt")


# ── scene-grouped KID ───────────────────────────────────────────────────────
def scene_sums(fa, ga, fb, gb, n_scene, block=8192, sym=False):
    """S [n_scene, n_scene] (fp64) of kernel sums between tiles fa (scene ids ga, sorted) and fb (gb),
    block by block; `sym`: fa is fb, upper blocks only.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    d = fa.shape[1]
    S = torch.zeros(n_scene, n_scene, dtype=torch.float64, device=DEV)
    for i in range(0, len(fa), block):
        A = fa[i:i + block].to(DEV, torch.float32)
        gA = ga[i:i + block].to(DEV)
        lo, hi = int(gA[0]), int(gA[-1]) + 1                 # rows of a block: a contiguous scene range
        for j in range(i if sym else 0, len(fb), block):
            B = fb[j:j + block].to(DEV, torch.float32)
            gB = gb[j:j + block].to(DEV)
            K = (A @ B.T / d + 1).pow_(3).double()
            R = torch.zeros(hi - lo, len(B), dtype=torch.float64, device=DEV).index_add_(0, gA - lo, K)
            S[lo:hi].index_add_(1, gB, R)
            if sym and j != i:
                S[:, lo:hi].index_add_(0, gB, R.T)
    return S


def self_terms(f, g, n_scene):
    f = f.to(DEV, torch.float32)
    k = ((f * f).sum(1) / f.shape[1] + 1).double() ** 3
    return torch.zeros(n_scene, dtype=torch.float64, device=DEV).index_add_(0, g.to(DEV), k)


def mmd_w(Sxx, Syy, Sxy, Dx, Dy, c, W):
    """Unbiased MMD^2 under scene weights W [n_scene, B] -> [B] (c: tiles per scene, both sides)."""
    def quad(S, U):
        return ((S @ U) * U).sum(0)
    wc, w2c = (W * c[:, None]).sum(0), (W * W * c[:, None]).sum(0)
    xx = (quad(Sxx, W) - (W * W * Dx[:, None]).sum(0)) / (wc ** 2 - w2c)
    yy = (quad(Syy, W) - (W * W * Dy[:, None]).sum(0)) / (wc ** 2 - w2c)
    return xx + yy - 2 * quad(Sxy, W) / (wc * wc)


def grouped_kid(X, Y, g, n_scene, W):
    """KID x 1000 of tiles X vs Y (same scenes, scene ids g sorted) on the full set and under each weight
    matrix of W {name: [n_scene, B]} (in chunks of 250 draws)."""
    Sxx, Syy = scene_sums(X, g, X, g, n_scene, sym=True), scene_sums(Y, g, Y, g, n_scene, sym=True)
    Sxy = scene_sums(X, g, Y, g, n_scene)
    Dx, Dy = self_terms(X, g, n_scene), self_terms(Y, g, n_scene)
    c = torch.bincount(g.to(DEV), minlength=n_scene).double()
    kid = lambda w: 1e3 * torch.cat([mmd_w(Sxx, Syy, Sxy, Dx, Dy, c, w[:, j:j + 250])  # noqa: E731
                                     for j in range(0, w.shape[1], 250)]).cpu()
    ones = torch.ones(n_scene, 1, dtype=torch.float64, device=DEV)
    return kid(ones).item(), {k: kid(w) for k, w in W.items()}


def scene_days(ids, base=None):
    """Day group of each sample id: date[:10] of the parquet's `stac:time_start`, as the curtain tables."""
    t = pd.read_parquet(Path(base or fdl_dir()) / "METADATA" / "collection.parquet",
                        columns=["internal:current_id", "stac:time_start"])
    day = dict(zip(t["internal:current_id"], t["stac:time_start"].astype(str).str[:10]))
    dates = [day[i] for i in ids]
    days = sorted(set(dates))
    return torch.tensor([days.index(d) for d in dates]), len(days)


def table(feat, crops=8, sources=tuple(SOURCES), boot=2000, base=None):
    feat = Path(feat)
    ids = [int(s) for s in (feat / "scenes.txt").read_text().split()]
    G, n_day = scene_days(ids, base)
    n = len(ids)
    W = {"day": boot_weights(n_day, boot, 1, DEV)[G.to(DEV)], "iid": boot_weights(n, boot, 0, DEV)}
    print(f"{n} scenes, {n_day} days, {crops} x {crops} tiles of {256 // crops} px", flush=True)
    X = torch.load(feat / f"obs_c{crops}.pt")
    g = torch.arange(n).repeat_interleave(crops * crops)
    assert len(X) == len(g)
    reps, rows = {}, []
    for s in sources:
        f = feat / f"ren_{s}_c{crops}.pt"
        if not f.exists():
            continue
        full, bt = grouped_kid(X, torch.load(f), g, n, W)
        reps[s] = (full, bt)
        rows.append(dict(source=s, pkid=full, **{f"se_{k}": x.std().item() for k, x in bt.items()}))
        print(f"{s}: {full:.2f} +- {bt['day'].std():.2f} (day)", flush=True)
    pairs = []
    names = list(reps)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = reps[a][0] - reps[b][0]
            row = dict(a=a, b=b, diff=d)
            for k in W:
                x = reps[a][1][k] - reps[b][1][k]
                row[f"se_{k}"] = x.std().item()
                row[f"p_flip_{k}"] = float(((x * np.sign(d)) <= 0).double().mean())
            pairs.append(row)
    rows, pairs = pd.DataFrame(rows), pd.DataFrame(pairs)
    rows.to_csv(feat / f"pkid_c{crops}.csv", index=False)
    pairs.to_csv(feat / f"pkid_pairs_c{crops}.csv", index=False)
    print(rows.round(3).to_string())
    return rows, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["features", "table"])
    p.add_argument("--renders", help="features: the scene files (`batch --stage render --out`)")
    p.add_argument("--feat", required=True)
    p.add_argument("--crops", type=int, nargs="+", default=[8], help="tiles per side (8: 32 px, the paper's)")
    p.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--fdl-dir", default=None, help="table: the parquet's days (default: FDL_DIR)")
    a = p.parse_args()
    if a.stage == "features":
        features(a.renders, a.feat, a.crops, a.sources)
    else:
        for c in a.crops:
            table(a.feat, c, a.sources, a.boot, a.fdl_dir)


if __name__ == "__main__":
    main()
