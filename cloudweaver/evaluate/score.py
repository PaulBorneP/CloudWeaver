"""The paper's scores of eval caches: the main, geometry and ablation tables, with bootstrap SEs.

    cloudweaver score scene <cache.pt> --name O --members 10      # per-scene sums + features (1 GPU)
    cloudweaver score scene <3D cache.pt> --name 3D               # an `ensemble` cache
    cloudweaver score table O 3D [--kid_from 3D=3D_kid]           # -> cells.csv, pairs.csv, rank.csv
    cloudweaver score pkid {features,table} ...                   # the renders' p-KID (render/pkid.py)

A cache holds per scene the members [N, A, 1, Z] (`oracle`, `ensemble`; a `weave` run's arm with `--arm
fill:n`) and the target in the stored [0, 1] space (log10 IWC over 1e-5..10 g m-3).

`scene` writes per scene, over every cell (clear sky included):
  n, sq, crps, abs, med_abs   counts and sums of the squared / absolute error of the ensemble mean
                              (in IWC), the fair CRPS and the absolute error of the median
  f_fake, f_real              Inception features (2048-d) of the first member's and the target's
                              whole curtain as one grey image
  geometry                    cells cloudy above stored `cloud_thr` (default 0.002; the paper's
                              geometry table: 0), the prediction by majority vote of the
                              members: tp / fp / fn of the cell and column masks, |error|
                              of cloud top, base and thickness (km), ncol
  rank                        histogram of the target's rank among the members (ties random,
                              values <= cloud_thr set to the floor)

`table` pools the scenes: RMSE, CRPS, MAE, MAE of the median (mg m-3), KID x 1000 (unbiased MMD^2,
cubic kernel), IoU (%), geometry MAEs (km), and the rank histogram. SEs: 2000 bootstrap draws over
test days (`day`, the paper's) and over scenes (`iid`); model differences on the same draws.

`pkid` scores the 6.2 um renders of the volumes against the observed band (the ablation's "Render"
column), with the same KID on 32 px tiles: `cloudweaver score pkid --help`.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cloudweaver.evaluate.common import norm_spec
from cloudweaver.plotting.style import LEVEL_M, level_altitudes_km, to_physical

MG = 1e3                                               # g m-3 -> mg m-3
CANVAS = 416                                           # cs_pad_length: wider than every curtain (max raw_W 404)
CLOUD_THR = 0.002
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GEO_KEYS = ("tp3", "fp3", "fn3", "tp2", "fp2", "fn2", "cth", "cbh", "width", "ncol")
RANK_SEED = 0


def to_iwc(x01):
    """Stored [0, 1] -> IWC (g m-3)."""
    return to_physical(x01, "iwc", space="stored")


def load_cache(path, arm=None, members=None):
    """An eval cache -> dict(ids, dates, pred: per scene [N, A, Z], target: per scene [A, Z]),
    memory-mapped; `members` keeps the first N.
    """
    blob = torch.load(path, weights_only=False, mmap=True)
    assert blob["normalization"]["iwc"] == norm_spec("iwc"), blob["normalization"]
    ci = list(blob["channel_names"]).index("iwc")
    preds = blob["y_hat_profile_data_list"]
    if arm is not None:
        fill, n = arm.split(":")
        preds = blob["fill_profile_data_list"][fill][int(n)]
    n_ens = int(blob.get("n_ensemble", 1))
    keep = n_ens if members is None else min(members, n_ens)
    pred = [(p[..., ci, :] if n_ens > 1 else p[None, :, ci, :])[:keep] for p in preds]
    return dict(ids=torch.as_tensor(np.asarray(torch.as_tensor(blob["patch_idx"]))), dates=list(blob["dates"]),
                pred=pred, target=[t[:, ci, :] for t in blob["dardar_profile_data_list"]], members=keep)


def fair_crps(x, y):
    """Per-cell fair CRPS of members x [N, ...] at y: E|X - y| - sum_{i,j} |x_i - x_j| / (2 N (N - 1))."""
    n = x.shape[0]
    term1 = (x - y).abs().mean(0)
    if n == 1:
        return term1
    w = (2 * torch.arange(1, n + 1, device=x.device, dtype=x.dtype) - n - 1).view(-1, *[1] * (x.dim() - 1))
    return term1 - 2 * (w * x.sort(dim=0).values).sum(0) / (2 * n * (n - 1))


def median(x):
    """Per-cell median of the members (mean of the middle two for even N), in stored space."""
    srt = x.sort(dim=0).values
    return (srt[(len(srt) - 1) // 2] + srt[len(srt) // 2]) / 2


def column_geometry(mask, alt_km):
    """Cloud mask [A, Z] (level 0 at the top) -> (cloudy [A], {cth, cbh, width: [A] km}). A level spans
    +-120 m around `alt_km`; a clear column is 0, 0, 0."""
    half = LEVEL_M / 2000.0
    cloudy = mask.any(1)
    top = mask.int().argmax(1)
    bot = mask.shape[1] - 1 - mask.flip(1).int().argmax(1)
    cth = torch.where(cloudy, alt_km[top] + half, 0.0)
    cbh = torch.where(cloudy, alt_km[bot] - half, 0.0)
    return cloudy, {"cth": cth, "cbh": cbh, "width": cth - cbh}


# ------------------------------------------------------------------------------------------- scene
@torch.no_grad()
def scene(cache, name, out_dir, members=None, arm=None, cloud_thr=CLOUD_THR, kid=True):
    from cloudweaver.model.metrics import InceptionFeatures
    net = InceptionFeatures().to(DEV) if kid else None
    c = load_cache(cache, arm, members)
    acc = {k: [] for k in ("n", "sq", "crps", "abs", "med_abs", "f_fake", "f_real", "rank", *GEO_KEYS)}
    alt = None
    gen = torch.Generator(device=DEV).manual_seed(RANK_SEED)
    for i, (p, t) in enumerate(zip(c["pred"], c["target"])):
        x01, t01 = p.to(DEV).float(), t.to(DEV).float()
        x, y = to_iwc(x01.double()), to_iwc(t01.double())
        d = x.mean(0) - y
        acc["n"].append(y.numel()); acc["sq"].append(float((d * d).sum()))
        acc["abs"].append(float(d.abs().sum())); acc["crps"].append(float(fair_crps(x, y).sum()))
        acc["med_abs"].append(float((to_iwc(median(x01.double())) - y).abs().sum()))
        if kid:
            for k, v in (("f_fake", x01[0]), ("f_real", t01)):
                acc[k].append(net(2 * v.clamp(0.0, 1.0) - 1, CANVAS, CANVAS).cpu())
        if alt is None:
            alt = torch.as_tensor(level_altitudes_km(t01.shape[1]), device=DEV).float()
        cloud = x01 > cloud_thr
        pm, tm = 2 * cloud.sum(0) > len(cloud), t01 > cloud_thr
        (pc, pg), (tc, tg) = column_geometry(pm, alt), column_geometry(tm, alt)
        for k, (a, b) in (("3", (pm, tm)), ("2", (pc, tc))):
            acc["tp" + k].append(int((a & b).sum())); acc["fp" + k].append(int((a & ~b).sum()))
            acc["fn" + k].append(int((~a & b).sum()))
        for g in ("cth", "cbh", "width"):
            acc[g].append(float((pg[g].double() - tg[g].double()).abs().sum()))
        acc["ncol"].append(t01.shape[0])
        xf = torch.where(x01 <= cloud_thr, 0.0, x01).reshape(len(x01), -1)
        yf = torch.where(t01 <= cloud_thr, 0.0, t01).reshape(-1)
        less, eq = (xf < yf).sum(0), (xf == yf).sum(0)
        rank = less + (torch.rand(less.shape, generator=gen, device=DEV) * (eq + 1)).long().clamp(max=eq)
        acc["rank"].append(torch.bincount(rank, minlength=len(x01) + 1).cpu().double())
        if i % 2000 == 0:
            print(f"  {i}/{len(c['target'])}", flush=True)
    out = dict(cache=str(cache), arm=arm, members=c["members"], cloud_thr=cloud_thr, ids=c["ids"], dates=c["dates"])
    for k, v in acc.items():
        if k.startswith("f_"):
            out[k] = torch.cat(v) if v else None
        elif k == "rank":
            out[k] = torch.stack(v)
        else:
            out[k] = torch.tensor(v, dtype=torch.float64)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_dir / f"{name}.pt")
    s = {k: out[k].sum().item() for k in acc if not k.startswith("f_") and k != "rank"}
    iou = lambda k: 100 * s["tp" + k] / (s["tp" + k] + s["fp" + k] + s["fn" + k])   # noqa: E731
    print(f"{name} ({c['members']} members): RMSE {MG * math.sqrt(s['sq'] / s['n']):.2f}  "
          f"CRPS {MG * s['crps'] / s['n']:.3f}  MAE {MG * s['abs'] / s['n']:.3f} (median "
          f"{MG * s['med_abs'] / s['n']:.3f}) mg m-3 | IoU column "
          f"{iou('2'):.1f} cell {iou('3'):.1f} % | thickness {s['width'] / s['ncol']:.2f} top "
          f"{s['cth'] / s['ncol']:.2f} base {s['cbh'] / s['ncol']:.2f} km -> {out_dir / f'{name}.pt'}")
    return out


# ------------------------------------------------------------------------------------------- table
def boot_weights(n, B, seed, device):
    """Multinomial bootstrap weights [n, B]: column b counts how often draw b picks each of n units."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(n, (B, n), generator=g)
    W = torch.zeros(B, n, dtype=torch.float64).scatter_add_(1, idx, torch.ones(B, n, dtype=torch.float64))
    return W.T.contiguous().to(device)


def ratio(num, den, W, sqrt=False):
    """sum num / sum den (its sqrt for the RMSE) on the full set and under every weight column."""
    f = torch.sqrt if sqrt else (lambda v: v)
    return f(num.sum() / den.sum()).item(), {k: f((w.T @ num) / (w.T @ den)).cpu() for k, w in W.items()}


# ── KID ─────────────────────────────────────────────────────────────────────
# Unbiased MMD^2 with the cubic kernel k(a, b) = (a.b / d + 1)^3, from scene-aggregated kernel sums
# S[a, b], self terms D[a] and item counts c[a], so the bootstrap resamples a scene's items together
# (a curtain is one item per scene; a p-KID scene has crops^2 tiles). Under scene weights w:
#
#   MMD^2_w = (w'Sxx w - sum w^2 Dx) / ((w.c)^2 - w^2.c) + (same for y) - 2 w'Sxy w / (w.c)^2
#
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


def kid(f_real, f_fake, W):
    """The curtain KID: `grouped_kid` with one item per scene."""
    n = len(f_real)
    out = grouped_kid(f_real, f_fake, torch.arange(n), n, W)
    torch.cuda.empty_cache()
    return out


def table(names, in_dir, out_dir, boot=2000, kid_from=()):
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    M = {m: torch.load(in_dir / f"{m}.pt", weights_only=False) for m in names}
    for spec in kid_from:                              # a model's KID features from another scene file, by id
        m, f = spec.split("=")
        k = torch.load(in_dir / f"{f}.pt", weights_only=False)
        pos = {int(v): j for j, v in enumerate(k["ids"])}
        o = torch.tensor([pos[int(v)] for v in M[m]["ids"]])
        M[m]["f_fake"], M[m]["f_real"] = k["f_fake"][o], k["f_real"][o]
    ids0 = M[names[0]]["ids"]
    order = {}
    for m, b in M.items():                             # every model in the first one's scene order
        pos = {int(v): j for j, v in enumerate(b["ids"])}
        assert set(pos) == {int(v) for v in ids0}, f"{m}: other scenes than {names[0]}"
        order[m] = torch.tensor([pos[int(v)] for v in ids0])
    m = next(m for m in names if M[m].get("dates") is not None)      # (a baseline's cache may carry none)
    dates = [str(M[m]["dates"][int(j)])[:10] for j in order[m]]
    days = sorted(set(dates))
    G = torch.tensor([days.index(d) for d in dates], device=DEV)
    n = len(ids0)
    print(f"{n} scenes, {len(days)} days", flush=True)
    W = {"day": boot_weights(len(days), boot, 1, DEV)[G], "iid": boot_weights(n, boot, 0, DEV)}

    rows, reps = [], {}
    for m, b in M.items():
        o = order[m]
        g = {k: b[k][o].to(DEV) for k in ("n", "sq", "crps", "abs", "med_abs", *GEO_KEYS) if b.get(k) is not None}
        res = {}                                       # each metric whose inputs the scene file has
        if "n" in g:
            res["RMSE"] = (MG, ratio(g["sq"], g["n"], W, sqrt=True))
            res["CRPS"] = (MG, ratio(g["crps"], g["n"], W))
            res["MAE"] = (MG, ratio(g["abs"], g["n"], W))
            if "med_abs" in g:
                res["MAE_median"] = (MG, ratio(g["med_abs"], g["n"], W))
        if b.get("f_fake") is not None:
            res["KID"] = (1.0, kid(b["f_real"][o].double(), b["f_fake"][o].double(), W))
        if "ncol" in g:
            for met, k in (("IoU_column", "2"), ("IoU_cell", "3")):
                res[met] = (100.0, ratio(g["tp" + k], g["tp" + k] + g["fp" + k] + g["fn" + k], W))
            for met, k in (("thickness", "width"), ("top", "cth"), ("base", "cbh")):
                res[met] = (1.0, ratio(g[k], g["ncol"], W))
        for met, (s, (full, bt)) in res.items():
            reps[m, met] = (s * full, {k: s * x for k, x in bt.items()})
            row = dict(model=m, metric=met, value=s * full)
            for k, x in bt.items():
                row[f"se_{k}"] = (s * x).std().item()
            rows.append(row)
    ranks = []
    for m, b in M.items():
        if b.get("rank") is not None:
            r = b["rank"][order[m]].to(DEV)                    # [scenes, N + 1]
            rel = lambda h: h / h.mean(-1, keepdim=True)       # noqa: E731
            row = {f"se_{k}": rel((w.T @ r)).std(0).cpu() for k, w in W.items()}
            for j, v in enumerate(rel(r.sum(0)).cpu()):
                ranks.append(dict(model=m, rank=j, rel_freq=v.item(), **{k: x[j].item() for k, x in row.items()}))
    pairs = []
    for (m1, met), (f1, b1) in reps.items():
        for (m2, met2), (f2, b2) in reps.items():
            if met == met2 and names.index(m1) < names.index(m2):
                d = f1 - f2
                row = dict(metric=met, a=m1, b=m2, diff=d)
                for k in b1:
                    x = b1[k] - b2[k]
                    row[f"se_{k}"] = x.std().item()
                    row[f"p_flip_{k}"] = float(((x * math.copysign(1, d)) <= 0).double().mean())
                pairs.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells, pairs = pd.DataFrame(rows), pd.DataFrame(pairs)
    cells.to_csv(out_dir / "cells.csv", index=False)
    pairs.to_csv(out_dir / "pairs.csv", index=False)
    if ranks:
        ranks = pd.DataFrame(ranks)
        ranks.to_csv(out_dir / "rank.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(cells.pivot(index="metric", columns="model", values="value").loc[cells.metric.unique()][names].round(2))
        print(pairs.round(3).to_string())
    print("->", out_dir / "cells.csv")
    return cells, pairs


def main():
    if sys.argv[1:2] == ["pkid"]:                     # imported here: it loads the render stack (pyproj)
        from cloudweaver.render import pkid
        sys.argv = [f"{sys.argv[0]} pkid", *sys.argv[2:]]
        return pkid.main()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("scene", help="per-scene sums and features of one cache")
    s.add_argument("cache")
    s.add_argument("--name", required=True)
    s.add_argument("--members", type=int, default=None, help="the first N draws (default: all)")
    s.add_argument("--arm", default=None, help="<fill>:<n curtains> of a `weave` cache, e.g. nn:200")
    s.add_argument("--cloud_thr", type=float, default=CLOUD_THR,
                   help="stored-space cloud threshold of the geometry and the rank histogram "
                        "(default %(default)s; the paper's geometry table: 0)")
    s.add_argument("--no_kid", action="store_true", help="no Inception features")
    s.add_argument("--out_dir", default="eval/scores")
    t = sub.add_parser("table", help="the tables of several scored caches, paired bootstrap")
    t.add_argument("names", nargs="+")
    t.add_argument("--kid_from", nargs="*", default=[], help="<name>=<scene file>: that model's KID features")
    t.add_argument("--boot", type=int, default=2000)
    t.add_argument("--in_dir", default="eval/scores")
    t.add_argument("--out_dir", default="eval/scores")
    sub.add_parser("pkid", add_help=False,
                   help="p-KID of the 6.2 um renders (the ablation's Render column): pkid {features,table}")
    a = p.parse_args()
    if a.stage == "scene":
        scene(a.cache, a.name, a.out_dir, a.members, a.arm, a.cloud_thr, not a.no_kid)
    else:
        table(a.names, a.in_dir, a.out_dir, a.boot, a.kid_from)


if __name__ == "__main__":
    main()
