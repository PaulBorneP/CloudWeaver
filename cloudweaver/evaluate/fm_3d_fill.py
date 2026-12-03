"""Hole-fill a `sweep3d` run offline from its stored curtains (`curtains/<row>.pt`).

The volume after n curtains is rebuilt as the sweep built it (fp16 curtains: ~5e-4 stored) and
filled by `--fills`. Per row `<cache_dir>/<name>/<row>.pt`; `--merge` adds them to the sweep's
cache as `<cache_dir>/fm_3d_<name>.pt`. Resumable; ranks take rows `rank::world_size`.

    python cloudweaver/evaluate/fm_3d_fill.py --cache_dir <sweep> --fills tv_moore [--merge]
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", ".env"],
    pythonpath=True,
    dotenv=True,
)

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from cloudweaver.evaluate.common import IMG, local_device, rank_world
from cloudweaver.evaluate.evaluate_fm_3d import norm_to_stored, write_merged
from cloudweaver.evaluate.fills import BATCHED_FILLS, fill_scenes


def out_name(args):
    return f"fills_{'-'.join(args.fills)}_tvl1-{args.tv_l1}_tol-{args.tv_tol:g}"


def load_row(cache, row):
    return (torch.load(cache / "curtains" / f"{row}.pt", weights_only=False),
            torch.load(cache / "track" / f"{row}.pt", weights_only=False))


@torch.no_grad()
def fill_batch(bigs, smalls, snapshots, name, args, device):
    """B scenes -> per scene {fills: {f: {n: [A, 1, Z]}}, track_hit: {n: BoolTensor[A]},
    tv_convergence: {f: {n: moore_fill's diag dict}}} (TV fills only)."""
    B = len(bigs)
    L = bigs[0]["curtains"][0].shape[-1]
    acc = torch.zeros(B, IMG * IMG, L, device=device)
    hits = torch.zeros(B, IMG * IMG, device=device)
    cloudsat_tracks = [(big["track_ys"].long(), big["track_xs"].long()) for big in bigs]
    out = [{"fills": {f: {} for f in args.fills}, "track_hit": {},
            "tv_convergence": {f: {} for f in args.fills}} for _ in range(B)]
    s = 0
    for n in snapshots:
        for b, big in enumerate(bigs):      # curtains s..n-1, as the sweep's index_put_
            for k in range(s, n):
                pix = (big["curtain_ys"][k].long() * IMG + big["curtain_xs"][k].long()).to(device)
                vals = 2.0 * big["curtains"][k][:, 0].to(device).float() - 1.0   # [A, Z] norm
                acc[b].index_put_((pix,), vals, accumulate=True)
                hits[b].index_put_((pix,), torch.ones_like(pix, dtype=hits.dtype),
                                   accumulate=True)
        s = n
        h = hits.view(B, IMG, IMG)
        vol = torch.where(h[..., None] > 0, acc.view(B, IMG, IMG, L) / h.clamp(min=1)[..., None],
                          float("nan")).permute(0, 3, 1, 2)           # [B, L, H, W]
        for f in args.fills:
            diag = []
            filled = fill_scenes(f, vol, h, name, args, diag)
            for b, (ys, xs) in enumerate(cloudsat_tracks):
                out[b]["fills"][f][n] = norm_to_stored(filled[b][:, ys, xs])
                if diag:
                    out[b]["tv_convergence"][f][n] = diag[b]
                out[b]["track_hit"][n] = (h[b][ys, xs] > 0).cpu()
    return out


def run(args):
    rank, env_world = rank_world()
    world = args.world_size if args.world_size is not None else env_world
    device = local_device(args.device, rank)
    cache = Path(args.cache_dir)
    meta = torch.load(cache / "meta.pt", weights_only=False)
    name = meta["channel_names"][0]
    snapshots = args.snapshots or meta["snapshots"]
    if snapshots[-1] > meta["sampling"]["n_curtains"]:
        raise SystemExit(f"--snapshots {snapshots} past the sweep's "
                         f"{meta['sampling']['n_curtains']} curtains")
    dest = cache / out_name(args)
    dest.mkdir(exist_ok=True)
    if rank == 0:
        torch.save({"fills": list(args.fills), "snapshots": snapshots,
                    "tv": {"lambda_tv": args.tv_lambda, "lambda_l1": args.tv_l1,
                           "n_iter": args.tv_iters, "tol": args.tv_tol},
                    "tv_batch": args.tv_batch, "compile": args.compile}, dest / "meta.pt")

    rows = sorted(int(p.stem) for p in (cache / "track").glob("*.pt"))[rank::world]
    todo = [r for r in rows if not (dest / f"{r}.pt").exists()]
    print(f"rank {rank}/{world}: {len(rows)} rows, {len(todo)} to fill | {args.fills} at "
          f"{snapshots} | device {device}")
    # one batch read ahead while the previous one solves
    with ThreadPoolExecutor(args.io_threads) as pool:
        chunks = [todo[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
        nxt = [pool.submit(load_row, cache, r) for r in chunks[0]] if chunks else []
        for i, chunk in enumerate(chunks):
            loaded = [fu.result() for fu in nxt]
            if i + 1 < len(chunks):
                nxt = [pool.submit(load_row, cache, r) for r in chunks[i + 1]]
            t0 = time.time()
            res = fill_batch([b for b, _ in loaded], [s for _, s in loaded], snapshots, name,
                             args, device)
            for row, r in zip(chunk, res):
                torch.save({"row": row, **r}, dest / f"{row}.pt")
            print(f"batch {i + 1}/{len(chunks)}: {len(chunk)} rows in {time.time() - t0:.0f}s")


def merge(args):
    cache = Path(args.cache_dir)
    dest = cache / out_name(args)
    fmeta = torch.load(dest / "meta.pt", weights_only=False)
    meta = torch.load(cache / "meta.pt", weights_only=False)
    rows = sorted(int(p.stem) for p in (cache / "track").glob("*.pt"))
    missing = [r for r in rows if not (dest / f"{r}.pt").exists()]
    if missing:
        print(f"warning: {len(missing)} rows not filled yet (e.g. {missing[:5]}); merging the rest")
    per, conv = [], []
    for r in rows:
        if r in set(missing):
            continue
        p = torch.load(cache / "track" / f"{r}.pt", weights_only=False)
        f = torch.load(dest / f"{r}.pt", weights_only=False)
        snaps = fmeta["snapshots"]
        p["fills"] = {k: {n: v[n] for n in snaps} for k, v in p["fills"].items()
                      if all(n in v for n in snaps)}
        p["fills"].update(f["fills"])
        p["track_hit"] = f["track_hit"]
        per.append(p)
        conv.append({"row": r, **f.get("tv_convergence", {})})
    fills = list(dict.fromkeys([*per[0]["fills"]]))
    meta = {**meta, "fills": fills, "snapshots": fmeta["snapshots"],
            "tv": fmeta["tv"], "offline_fills": {**fmeta, "dir": str(dest)}}
    write_merged(per, meta, cache, cache / f"fm_3d_{out_name(args)}.pt")
    write_convergence(conv, fmeta, cache / f"fm_3d_{out_name(args)}_convergence.pt")


def write_convergence(conv, fmeta, out):
    """Per-row TV solver curves -> one file + a summary of which scenes converged."""
    tol, cap = fmeta["tv"]["tol"], fmeta["tv"]["n_iter"]
    blob = {"tv": fmeta["tv"], "tv_batch": fmeta["tv_batch"]}
    for f in fmeta["fills"]:
        for n in fmeta["snapshots"]:
            ds = [(c["row"], c[f][n]) for c in conv if n in c.get(f, {})]
            if not ds:
                continue
            K = max(len(d["it"]) for _, d in ds)
            pad = lambda key: torch.stack([torch.nn.functional.pad(
                d[key].double(), (0, K - len(d[key])), value=float("nan")) for _, d in ds])
            rel = pad("rel")
            last = torch.tensor([len(d["it"]) - 1 for _, d in ds])
            idx = torch.arange(len(ds))
            rec = dict(rows=torch.tensor([r for r, _ in ds]),
                       converged=torch.tensor([d["converged"] for _, d in ds]),
                       n_iter=torch.tensor([d["n_iter"] for _, d in ds]),
                       it=pad("it"), rel=rel, energy=pad("energy"))
            rec["final_rel"] = rel[idx, last]
            rec["final_energy"] = rec["energy"][idx, last]
            blob.setdefault(f, {})[n] = rec
            nc = int(rec["converged"].sum())
            q = torch.quantile(rec["final_rel"], torch.tensor([0.5, 0.9, 0.99, 1.0]).double())
            print(f"{f} @{n}: {nc}/{len(ds)} scenes converged (rel < {tol:g}); "
                  f"{int((rec['n_iter'] >= cap).sum())} in chunks that hit the {cap}-iter cap; "
                  f"final rel p50 {q[0]:.1e} p90 {q[1]:.1e} p99 {q[2]:.1e} max {q[3]:.1e}")
    torch.save(blob, out)
    print("->", out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache_dir", required=True, help="an evaluate_fm_3d.py --out_dir")
    p.add_argument("--fills", nargs="+", default=["tv_moore"], choices=BATCHED_FILLS)
    p.add_argument("--snapshots", type=int, nargs="+", default=None,
                   help="curtain counts to fill at; default the sweep's own snapshots")
    p.add_argument("--tv_lambda", type=float, default=1.0)
    p.add_argument("--tv_l1", type=float, default=0.001,
                   help="l1 weight of tv_iso / tv_moore")
    p.add_argument("--tv_iters", type=int, default=2000)
    p.add_argument("--tv_tol", type=float, default=1e-5,
                   help="TV solves stop once every scene's hole-only relative change per "
                        "iteration is below this")
    p.add_argument("--batch_size", type=int, default=32, help="scenes read and filled together")
    p.add_argument("--tv_batch", type=int, default=8,
                   help="scenes per TV-L1 solve; 1 = the exact per-scene fill")
    p.add_argument("--no_compile", dest="compile", action="store_false",
                   help="eager TV solvers (compile costs ~1 min per volume shape)")
    p.add_argument("--io_threads", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--world_size", type=int, default=None,
                   help="default SLURM_NTASKS/WORLD_SIZE, else 1")
    p.add_argument("--merge", action="store_true",
                   help="gather <name>/*.pt over the sweep's rows into fm_3d_<name>.pt")
    args = p.parse_args()
    if args.snapshots:
        args.snapshots = sorted(set(args.snapshots))
    merge(args) if args.merge else run(args)


if __name__ == "__main__":
    main()
