"""p-KID: KID of the 6.2 um renders against the observed band, on 32 px tiles (the ablation's
"Render" column).

    cloudweaver score pkid features --renders <render --out> --feat <dir>     # 1 GPU
    cloudweaver score pkid table --feat <dir>

features: for every scene carrying `obs` and all `ren_<source>`, each 256 px image cut into
crops x crops tiles, drawn in the figures' grey scale (`WV_RANGE_K`, cold = white) and encoded by
torch-fidelity's Inception (2048-d) -> <feat>/<key>_c<crops>.pt.

table: KID x 1000 of each source's tiles against the observed tiles (unbiased MMD^2, cubic
kernel), with SEs from 2000 bootstrap draws over test days and over scenes, a scene's tiles
resampled together: `score.grouped_kid`, the curtain KID's code with crops^2 tiles per scene.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cloudweaver.evaluate.score import boot_weights, grouped_kid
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
