"""Filled 3D IWC volumes of a `weave` run (from its curtains/), for the renders.

    <out>/<folder>/<row>.npz    `iwc` [80, 256, 256] float32, g m-3, level 0 on top, 0 = clear sky
    <out>/rows.csv              `row,sample_id` (`render --rows-csv`)

The folders are `render.batch.SOURCES`'s: the random sweep's nn / tv_moore / bilinear fills go to
random_nn / random_tv / random_bilinear, another sweep's to `--folder` (random_indep, parallel,
crisscross). Rows: the first `--n_rows` of the sweep's subset. Resumable; ranks take `rank::world_size`.

    cloudweaver volumes --cache_dir <weave out_dir> --out <dir> [--fills nn] [--folder parallel]
"""

import pyrootutils

root = pyrootutils.setup_root(search_from=__file__, indicator=[".git", ".env"], pythonpath=True,
                              dotenv=True)

import argparse  # noqa: E402
import csv  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cloudweaver.evaluate.common import IMG, local_device, rank_world  # noqa: E402
from cloudweaver.evaluate.fills import fill_scenes  # noqa: E402
from cloudweaver.model.curtain_probe import mean_volume  # noqa: E402
from cloudweaver.plotting.style import bounds, to_display  # noqa: E402

NAME = "iwc"
FOLDERS = {"nn": "random_nn", "tv_moore": "random_tv", "bilinear": "random_bilinear"}  # render.batch.SOURCES


def to_iwc(norm):
    """Normalized [L, H, W] -> g m-3 float32, the clear-sky floor (and 0.001 decade above) -> 0."""
    d = to_display(norm.float().cpu().numpy(), NAME)
    return np.where(d > bounds(NAME)[0] + 1e-3, 10.0 ** d, 0.0).astype(np.float32)


def save(path, **arrays):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)   # a killed job never leaves a half-written scene


def load_curtains(cache, row):
    """A sweep's stored curtains of one row (`weave`'s `curtains/<row>.pt`)."""
    return torch.load(cache / "curtains" / f"{row}.pt", weights_only=False)


@torch.no_grad()
def volumes(bigs, n, device):
    """The volume after the first `n` stored curtains, painted as the sweep painted it (fp16
    curtains: ~5e-4 stored) -> ([B, L, H, W] normalized, NaN holes; hits [B, H, W])."""
    B, L = len(bigs), bigs[0]["curtains"][0].shape[-1]
    acc = torch.zeros(B, IMG, IMG, 1, L, device=device)
    hits = torch.zeros(B, IMG, IMG, device=device)
    for b, big in enumerate(bigs):
        for k in range(n):
            ys = big["curtain_ys"][k].long().to(device)
            xs = big["curtain_xs"][k].long().to(device)
            vals = 2.0 * big["curtains"][k].to(device).float() - 1.0      # [A, 1, L] stored -> norm
            acc[b].index_put_((ys, xs), vals, accumulate=True)
            hits[b].index_put_((ys, xs), torch.ones_like(ys, dtype=hits.dtype), accumulate=True)
    return mean_volume(acc, hits, 0), hits


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache_dir", type=Path, required=True, help="a `cloudweaver weave` --out_dir")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n_curtains", type=int, default=200)
    p.add_argument("--n_rows", type=int, default=10541, help="first N rows of the sweep's subset")
    p.add_argument("--fills", nargs="+", default=list(FOLDERS), choices=list(FOLDERS))
    p.add_argument("--folder", default=None,
                   help="with one --fills: its folder under --out (e.g. parallel), instead of FOLDERS'")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--tv_lambda", type=float, default=1.0)
    p.add_argument("--tv_l1", type=float, default=0.001)
    p.add_argument("--tv_iters", type=int, default=2000)
    p.add_argument("--tv_tol", type=float, default=5e-4,
                   help="1e-5 runs into the --tv_iters cap; from an NN start 5e-4 takes ~125 iterations")
    p.add_argument("--tv_batch", type=int, default=8)
    p.add_argument("--no_compile", dest="compile", action="store_false")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, default=0, help="first N scenes of this rank (testing)")
    args = p.parse_args()
    if args.folder:
        if len(args.fills) != 1:
            p.error("--folder names the folder of a single --fills")
        FOLDERS[args.fills[0]] = args.folder

    rank, world = rank_world()
    device = local_device(args.device, rank)
    rows = torch.load(args.cache_dir / "subset.pt")["rows"][:args.n_rows]
    for f in args.fills:
        (args.out / FOLDERS[f]).mkdir(parents=True, exist_ok=True)
    if rank == 0:           # the sample ids come from the cheap track files
        with open(args.out / "rows.csv", "w", newline="") as h:
            w = csv.writer(h)
            w.writerow(["row", "sample_id"])
            for r in rows:
                w.writerow([r, torch.load(args.cache_dir / "track" / f"{r}.pt", weights_only=False)["sample_id"]])

    def done(r):
        return all((args.out / FOLDERS[f] / f"{r}.npz").exists() for f in args.fills)

    mine = [r for r in rows[rank::world] if not done(r)]
    if args.limit:
        mine = mine[:args.limit]
    print(f"rank {rank}/{world}: {len(mine)} scenes to do, fills {args.fills}, {args.n_curtains} curtains", flush=True)
    t0 = time.time()
    for i in range(0, len(mine), args.batch_size):
        chunk = mine[i:i + args.batch_size]
        bigs = [load_curtains(args.cache_dir, r) for r in chunk]
        vol, h = volumes(bigs, args.n_curtains, device)
        for f in args.fills:
            t1 = time.time()
            diag = []
            filled = fill_scenes(f, vol, h, NAME, args, diag)
            for b, r in enumerate(chunk):
                save(args.out / FOLDERS[f] / f"{r}.npz", iwc=to_iwc(filled[b]))
            if rank == 0 and i == 0:
                its = f", {diag[0]['n_iter']} iterations, converged {diag[0]['converged']}" if diag else ""
                print(f"{f}: {(time.time() - t1) / len(chunk):.2f} s/scene{its}", flush=True)
        n = i + len(chunk)
        print(f"rank {rank}: {n}/{len(mine)}, {(time.time() - t0) / n:.2f} s/scene", flush=True)


if __name__ == "__main__":
    main()
