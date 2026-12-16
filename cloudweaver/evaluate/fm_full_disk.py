"""3D ice cloud over a SEVIRI full disk: 256 px tiles, each inpainted from its overlap with earlier ones.

The disk (`scripts/fdl_full_disk.py`'s `full_disk.tif`) is cut into tiles every `--stride` px.
Each tile is swept like a test scene (`CurtainProbe.sweep_sequential_batched`), starting from the
volume the tiles before it painted in its overlap, so clouds continue across tile edges. Tiles
are solved in waves (`tile_waves`: 2i + j), which gives each tile the state a one-at-a-time
raster sweep would.

Tiles lie on the disk with every pixel within `--max-satz` (70 deg, the most oblique FDL view);
`--whole-disk` keeps every tile touching the disk. `--bbox` / `--window` restrict the canvas.
`--cond-stride N` averages the backbone features over windows every N px.
`--no-overlap-context` solves every tile alone (the ablation). `--extend-from <run>` adds tiles
to a finished run; `--refine` adds a pass over tiles shifted by stride / 2.

Output (`--out-dir`): meta.json, acc.npy / hits.npy (running sums, normalized; volume = acc /
hits), progress.json (resumable per wave), iwp_{curtains,filled}.npy, cth / cbh, overview.png,
curtain.png, and summary.json: the seam ratio (neighbour differences across tile edges over all
neighbour differences, ~1 = invisible seams) and, if the slot has FDL tiles, the MAE against
their CloudSat curtains.

    cloudweaver full-disk --whole-disk                             # the paper's figure
    cloudweaver full-disk --bbox -10 30 30 60 --n-curtains 100       # Europe, quick
    cloudweaver full-disk --finalize-only --out-dir <run>          # redo the products
"""

import pyrootutils

root = pyrootutils.setup_root(__file__, indicator=[".git", ".env"], pythonpath=True, dotenv=True)

import argparse
import json
import time
from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")                       # headless: this script only writes files
import matplotlib.pyplot as plt             # noqa: E402
from matplotlib import patheffects          # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar  # noqa: E402
import numpy as np                          # noqa: E402
import pandas as pd                         # noqa: E402
import rasterio                             # noqa: E402
import torch                                # noqa: E402
from omegaconf import OmegaConf             # noqa: E402
from pyproj import CRS, Geod, Transformer   # noqa: E402
from rasterio.windows import Window         # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

from cloudweaver.data.full_disk import (IR108, MAX_SATZ, RGB_REFL, SATZ, SUNZ, TILE,  # noqa: E402
                                dataset_coverage, fdl_date, scan_end_time, tile_grid,
                                tile_sample, tile_waves)
from cloudweaver.evaluate.common import load_hardware, load_model  # noqa: E402
from cloudweaver.evaluate.common import build_dataset  # noqa: E402
from cloudweaver.evaluate.weave import real_track  # noqa: E402
from cloudweaver.plotting.topview import cloud_heights, log_field, water_path  # noqa: E402
from cloudweaver.model.curtain_probe import CurtainProbe  # noqa: E402
from cloudweaver.plotting.style import (CMAP, LEVEL_M, bounds,  # noqa: E402
                                level_altitudes_km, to_display)
from cloudweaver.plotting.curtain import add_colorbar
from cloudweaver.plotting.scene import NR_NORM, scene_rgb  # noqa: E402
from cloudweaver.utils.seeding import derive_seed  # noqa: E402

DEFAULT_SLOT = "MSG4-SEVI-MSG15-0100-NA-20181130124242.828000000Z-NA"  # the paper's full-disk figure
IMAGE_TRANSFORMS = ("NormalizeImage", "AddTimeChannels", "FillNaN")
CURTAIN_TRANSFORMS = ("NormalizeCloudSat",)     # nothing to apply them to: there is no curtain
# log10 IWP [g m^-2] range of the maps: 1 to 10^4, clear sky at the floor
IWP_V = (0.0, 4.0)
# km ranges of the height maps (CTH and CBH share one)
HEIGHT_V = (4.0, 18.0)
THICK_V = (0.0, 13.0)
# meta keys a resume must agree with: anything that changes what acc / hits hold
RESUME_KEYS = ("slot", "ckpt", "stride", "window", "max_satz", "n_curtains",
               "curtain_sampler", "curtain_order", "sampling", "seed", "context", "tiles",
               "extended_from", "refine_tiles", "cond_stride")     # absent from meta.json unless --refine / --cond-stride
# what an --extend-from run must share with the run it extends (window and tiles may grow)
EXTEND_KEYS = ("slot", "ckpt", "stride", "n_curtains", "curtain_sampler", "curtain_order",
               "sampling", "seed", "context", "gen_channels", "channel", "cond_stride")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--disk", default=str(root / "DATA" / "full_disk" / DEFAULT_SLOT),
                   help="scripts/fdl_full_disk.py's output dir (holds full_disk.tif)")
    p.add_argument("--ckpt", default=None,
                   help="release checkpoint (default: checkpoints/cloudweaver_fdl.pt)")
    p.add_argument("--hardware", default="auto", help="configs/hardware/<name>.yaml, auto, none")
    p.add_argument("--stride", type=int, default=192,
                   help="tile step in px; overlap = 256 - stride. 192 tiles the 3712 disk exactly")
    p.add_argument("--bbox", type=float, nargs=4, default=None,
                   metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    p.add_argument("--window", type=int, nargs=4, default=None, metavar=("R0", "R1", "C0", "C1"),
                   help="canvas rows R0:R1, cols C0:C1 of the disk instead of --bbox: a block of "
                        "tiles placed exactly (a lon/lat box is curved on the grid)")
    p.add_argument("--max-satz", type=float, default=MAX_SATZ)
    p.add_argument("--whole-disk", action="store_true",
                   help="every tile with a pixel on the disk, no satellite-zenith limit")
    p.add_argument("--extend-from", default=None,
                   help="a finished run's out dir: copy its volume, solve only the tiles it lacks")
    p.add_argument("--n-curtains", type=int, default=200, help="curtains per tile = ODE solves (the paper: 200)")
    p.add_argument("--curtain-sampler", default="emptiest",
                   choices=CurtainProbe.CURTAIN_SAMPLERS)
    p.add_argument("--curtain-order", default="flight",
                   choices=CurtainProbe.CURTAIN_ORDERS,
                   help="curtain pixel ordering: flight (default) or row_major")
    p.add_argument("--steps", type=int, default=10, help="ODE steps (the paper: 10)")
    p.add_argument("--sampling-method", default="euler", choices=["euler", "heun"])
    p.add_argument("--seed", type=int, default=0, help="tile curtains + noise: (seed, row0, col0)")
    p.add_argument("--channel", default=None, help="mapped channel; default iwc if generated")
    p.add_argument("--batch-size", type=int, default=16, help="tiles per solve, within a wave")
    p.add_argument("--refine", action="store_true",
                   help="second pass: tiles shifted by stride / 2, started from the painted "
                        "volume, so every first-pass seam lies inside one (needs an even stride)")
    p.add_argument("--cond-stride", type=int, default=None,
                   help="average the conditioner features over 256 px windows every N px of the "
                        "canvas (sin^2 weights) and give each tile its slice of the mean")
    p.add_argument("--no-overlap-context", action="store_true",
                   help="ablation: solve every tile from an empty volume, average the overlaps")
    p.add_argument("--split", default=None,
                   help="split holding the slot's FDL tiles for the CloudSat score (default: "
                        "whichever split they are in)")
    p.add_argument("--graticule", action="store_true",
                   help="draw lon/lat lines on the overview panels")
    p.add_argument("--no-curtains-panel", action="store_true",
                   help="overview as scene | filled IWP only, the layout icn_full_disk.py draws")
    p.add_argument("--fdl-border", action="store_true",
                   help="outline the FDL dataset's coverage (every MSG tile) on the maps")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--finalize-only", action="store_true", help="only redo the products")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def image_transforms(cfg):
    """The run's test transforms minus the curtain ones -> callable on a `tile_sample` dict."""
    tcfg = cfg.data.transforms.get("test")
    kinds = {n: str(OmegaConf.select(tcfg, f"{n}._target_", default="")).rsplit(".", 1)[-1]
             for n in tcfg.order}
    unknown = {n: k for n, k in kinds.items() if k not in IMAGE_TRANSFORMS + CURTAIN_TRANSFORMS}
    if unknown:     # an image transform dropped here would feed the model an unseen input
        raise SystemExit(f"unknown transforms in the run's config: {unknown}")
    fns = [hydra.utils.instantiate(tcfg[n]) for n in tcfg.order if kinds[n] in IMAGE_TRANSFORMS]

    def apply(d):
        for f in fns:
            d = f(d=d)
        return d
    return apply


def lonlat(transform, crs, window):
    """Pixel-centre (lon, lat) of rows r0:r1, cols c0:c1 of the grid, NaN off the disk."""
    r0, r1, c0, c1 = window
    jj, ii = np.meshgrid(np.arange(c0, c1) + 0.5, np.arange(r0, r1) + 0.5)
    x, y = transform * (jj, ii)
    tr = Transformer.from_crs(CRS.from_wkt(crs.to_wkt()), CRS.from_epsg(4326), always_xy=True)
    lon, lat = tr.transform(x, y)
    bad = ~(np.isfinite(lon) & np.isfinite(lat))
    lon[bad] = np.nan
    lat[bad] = np.nan
    return lon, lat


def usable(args, src):
    """[H, W] bool: every band finite and, unless --whole-disk, satellite zenith <= --max-satz."""
    valid = np.isfinite(src.read()).all(0)
    if not getattr(args, "whole_disk", False):
        valid &= src.read(SATZ + 1) <= args.max_satz
    return valid


def plan(args, src):
    """Valid-pixel mask -> (canvas window (r0, r1, c0, c1), tiles in raster order, refine tiles)."""
    whole = getattr(args, "whole_disk", False)
    valid = usable(args, src)
    r0, r1, c0, c1 = 0, src.height, 0, src.width
    if getattr(args, "window", None) is not None:
        if args.bbox is not None:
            raise SystemExit("--window and --bbox both set the canvas: pass one")
        r0, r1, c0, c1 = args.window
    elif args.bbox is not None:
        lon_min, lat_min, lon_max, lat_max = args.bbox
        lon, lat = lonlat(src.transform, src.crs, (0, src.height, 0, src.width))
        inside = valid & (lon >= lon_min) & (lon <= lon_max) & (lat >= lat_min) & (lat <= lat_max)
        if not inside.any():
            raise SystemExit(f"--bbox {args.bbox} holds no usable pixel")
        rows, cols = np.nonzero(inside.any(1))[0], np.nonzero(inside.any(0))[0]
        r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    tiles = tile_grid(valid, args.stride, (r0, r1, c0, c1), partial=whole)
    if not tiles:
        raise SystemExit("no tile lies entirely on usable pixels")
    # shrink the canvas to the tiles' union, which is all that is ever painted
    r0, c0 = min(t[2] for t in tiles), min(t[3] for t in tiles)
    r1, c1 = max(t[2] for t in tiles) + TILE, max(t[3] for t in tiles) + TILE
    refine = []
    if args.refine:
        if args.stride % 2:
            raise SystemExit(f"--refine shifts by stride / 2: stride {args.stride} is odd")
        half = args.stride // 2
        refine = tile_grid(valid, args.stride, (r0 + half, r1, c0 + half, c1), partial=whole)
        if not refine:
            raise SystemExit("--refine: no shifted tile lies inside the canvas")
    return (r0, r1, c0, c1), tiles, refine


def default_out_dir(args, slot):
    tag = f"{slot.split('-')[0]}_{scan_end_time(slot):%Y%m%d%H%M}_s{args.stride}_n{args.n_curtains}"
    if args.bbox is not None:
        tag += "_bbox" + "_".join(f"{v:g}" for v in args.bbox)
    if args.window is not None:
        tag += "_win" + "_".join(map(str, args.window))
    tag += ("_whole" if args.whole_disk else "") + ("_ext" if args.extend_from else "")
    tag += f"_seed{args.seed}"
    tag += "_refine" if args.refine else ""
    tag += f"_cs{args.cond_stride}" if args.cond_stride else ""
    tag += "_indep" if args.no_overlap_context else ""
    return root / "eval" / "full_disk" / tag


def cond_canvas(args, model, tf, src, date, window, tiles, dev):
    """Backbone features averaged over overlapping windows -> (feat [D, h, w], weight [h, w]) on the
    CPU; a tile reads `feat / weight` over its slice.
    """
    r0, r1, c0, c1 = window
    positions = {(row, col) for _, _, row, col in
                 tile_grid(usable(args, src), args.cond_stride, window,
                           partial=getattr(args, "whole_disk", False))}
    positions |= {(t[2], t[3]) for t in tiles}
    positions = sorted(positions)
    conditioner = model.conditioner
    num = torch.zeros(conditioner.embed_dim, r1 - r0, c1 - c0)
    den = torch.zeros(r1 - r0, c1 - c0)
    ramp = torch.sin(torch.pi * (torch.arange(TILE) + 0.5) / TILE) ** 2
    weight = (ramp[:, None] * ramp[None, :])
    t0 = time.time()
    for lo in range(0, len(positions), args.batch_size):
        chunk = positions[lo:lo + args.batch_size]
        samples = [tf(tile_sample(src.read(window=Window(col, row, TILE, TILE)), date))
                   for row, col in chunk]
        image = torch.from_numpy(np.stack([s["image"] for s in samples])).to(dev)
        with torch.no_grad():
            feat = conditioner.features(model.cond_input({"image": image})).float().cpu()
        for f, (row, col) in zip(feat, chunk):
            y, x = row - r0, col - c0
            num[:, y:y + TILE, x:x + TILE] += f * weight
            den[y:y + TILE, x:x + TILE] += weight
    print(f"conditioner features averaged over {len(positions)} windows (stride "
          f"{args.cond_stride}) in {time.time() - t0:.0f}s", flush=True)
    return num, den


# ---- the sweep -----------------------------------------------------------------------------
def solve(args, model, cfg, src, slot, window, tiles, out_dir, meta):
    r0, r1, c0, c1 = window
    h, w = r1 - r0, c1 - c0
    n_gen, (L, _) = model.out_channels, model.img_size
    prog_f = out_dir / "progress.json"
    done = json.loads(prog_f.read_text())["done_waves"] if prog_f.exists() else 0
    mode = "r+" if prog_f.exists() else "w+"
    acc = np.lib.format.open_memmap(out_dir / "acc.npy", mode=mode, dtype=np.float32,
                                    shape=(h, w, n_gen, L))
    hits = np.lib.format.open_memmap(out_dir / "hits.npy", mode=mode, dtype=np.float32,
                                     shape=(h, w))
    todo, todo_refine = tiles, [tuple(t) for t in meta.get("refine_tiles", [])]
    if meta.get("extended_from"):
        prev_dir = Path(meta["extended_from"])
        prev = json.loads((prev_dir / "meta.json").read_text())
        have = {(t[2], t[3]) for t in prev["tiles"] + prev.get("refine_tiles", [])}
        todo = [t for t in tiles if (t[2], t[3]) not in have]
        todo_refine = [t for t in todo_refine if (t[2], t[3]) not in have]
        if not prog_f.exists():                  # copy the old volume in, once
            pr0, pr1, pc0, pc1 = prev["window"]
            dy, dx = pr0 - r0, pc0 - c0
            p_acc = np.load(prev_dir / "acc.npy", mmap_mode="r")
            hits[dy:dy + pr1 - pr0, dx:dx + pc1 - pc0] = np.load(prev_dir / "hits.npy")
            for lo in range(0, pr1 - pr0, TILE):  # strips: the volume is GBs
                acc[dy + lo:dy + min(lo + TILE, pr1 - pr0), dx:dx + pc1 - pc0] = \
                    p_acc[lo:lo + TILE]
            acc.flush()
            hits.flush()
            prog_f.write_text(json.dumps({"done_waves": 0}))
            print(f"copied {len(have)} tiles from {prev_dir}")
    # the refine tiles come after every first-pass tile: they start from what those painted
    waves = [wv for ts in (todo, todo_refine) if ts for wv in tile_waves(ts, args.stride)]
    print(f"{len(todo) + len(todo_refine)} tiles to solve in {len(waves)} waves"
          f"{f' ({len(todo_refine)} of them the refine pass)' if todo_refine else ''}, "
          f"canvas {h} x {w} | "
          f"{'overlap as context' if meta['context'] else 'independent tiles'} | "
          f"{done} waves already done")
    if done >= len(waves):
        return

    date = fdl_date(scan_end_time(slot))
    tf = image_transforms(cfg)
    dev = next(model.parameters()).device
    if args.cond_stride:
        cond_num, cond_den = cond_canvas(args, model, tf, src, date, window,
                                         list(tiles) + todo_refine, dev)
    probe = CurtainProbe(n_curtains=args.n_curtains, gen_batch=args.batch_size,
                         curtain_sampler=args.curtain_sampler, curtain_order=args.curtain_order,
                         steps=args.steps, channel=meta["channel"])
    t_start, n_solved = time.time(), 0
    for k in range(done, len(waves)):
        wave, t0, results = waves[k], time.time(), []
        for lo in range(0, len(wave), args.batch_size):
            chunk = wave[lo:lo + args.batch_size]
            wins = [(row - r0, col - c0) for _, _, row, col in chunk]
            samples = [tf(tile_sample(src.read(window=Window(col, row, TILE, TILE)), date))
                       for _, _, row, col in chunk]
            batch = {"image": torch.from_numpy(np.stack([s["image"] for s in samples])).to(dev),
                     "overpass_mask": torch.zeros(len(chunk), TILE, TILE, device=dev)}
            if meta["context"]:
                state = {"acc": torch.from_numpy(np.stack([acc[y:y + TILE, x:x + TILE]
                                                           for y, x in wins])).to(dev),
                         "hits": torch.from_numpy(np.stack([hits[y:y + TILE, x:x + TILE]
                                                            for y, x in wins])).to(dev)}
            else:
                state = {"acc": torch.zeros(len(chunk), TILE, TILE, n_gen, L, device=dev),
                         "hits": torch.zeros(len(chunk), TILE, TILE, device=dev)}
            # one integer per (run seed, tile position): its curtains and its sweep noise
            seeds = [derive_seed(args.seed, row, col) for _, _, row, col in chunk]
            cond_feat = None
            if args.cond_stride:
                cond_feat = torch.stack([cond_num[:, y:y + TILE, x:x + TILE]
                                         / cond_den[y:y + TILE, x:x + TILE] for y, x in wins]).to(dev)
            _, _, n_ctx = probe.sweep_sequential_batched(model, batch, seeds, state=state,
                                                         cond_feat=cond_feat)
            results.append((wins, state["acc"].cpu().numpy(), state["hits"].cpu().numpy(),
                            n_ctx.float().mean(0).tolist()))
        # written only once the whole wave is solved, so a resume redoes it from a clean state
        for wins, a, ht, _ in results:
            for b, (y, x) in enumerate(wins):
                if meta["context"]:              # the tile's final volume, overlap included
                    acc[y:y + TILE, x:x + TILE] = a[b]
                    hits[y:y + TILE, x:x + TILE] = ht[b]
                else:                            # averaged with the other tiles afterwards
                    acc[y:y + TILE, x:x + TILE] += a[b]
                    hits[y:y + TILE, x:x + TILE] += ht[b]
        acc.flush()
        hits.flush()
        prog_f.write_text(json.dumps({"done_waves": k + 1}))
        n_solved += len(wave)
        ctx = np.mean([c for *_, cs in results for c in cs])
        rate = (time.time() - t_start) / n_solved
        print(f"wave {k + 1}/{len(waves)}: {len(wave)} tiles in {time.time() - t0:.0f}s | "
              f"mean ctx {ctx:.0f} cols/curtain | ETA "
              f"{rate * sum(len(v) for v in waves[k + 1:]) / 60:.0f} min", flush=True)


# ---- products ------------------------------------------------------------------------------
def column_volume(acc, hits, ch, name, rows):
    """Rows `rows` of the canvas -> display-space volume [L, n, w], NaN where unpainted."""
    a, ht = np.asarray(acc[rows, :, ch, :]), np.asarray(hits[rows])
    with np.errstate(invalid="ignore", divide="ignore"):
        vol = np.where(ht[..., None] > 0, a / ht[..., None], np.nan)
    return to_display(vol.transpose(2, 0, 1), name)


def tile_cover(shape, tiles, window):
    cover = np.zeros(shape, bool)
    for _, _, row, col in tiles:
        cover[row - window[0]:row - window[0] + TILE, col - window[2]:col - window[2] + TILE] = True
    return cover


def seam_ratio(f, tiles, window):
    """Mean |neighbour difference| of `f` across tile edges over the mean across all neighbours."""
    h, w = f.shape
    seam_x, seam_y = np.zeros((h, w - 1), bool), np.zeros((h - 1, w), bool)
    for _, _, row, col in tiles:
        y, x = row - window[0], col - window[2]
        for e in (x, x + TILE):                     # pair (e-1, e) straddles a vertical edge
            if 0 < e < w:
                seam_x[y:y + TILE, e - 1] = True
        for e in (y, y + TILE):
            if 0 < e < h:
                seam_y[e - 1, x:x + TILE] = True
    dx, dy = np.abs(np.diff(f, axis=1)), np.abs(np.diff(f, axis=0))
    ok_x, ok_y = np.isfinite(dx), np.isfinite(dy)
    seam = np.r_[dx[seam_x & ok_x], dy[seam_y & ok_y]]
    every = np.r_[dx[ok_x], dy[ok_y]]
    return float(seam.mean() / every.mean()) if seam.size and every.mean() > 0 else float("nan")


def cloudsat_score(cfg, slot, split, src, window, nn_idx, cover, acc, hits, ch, name):
    """The filled volume along the slot's real CloudSat tracks vs the measured curtains."""
    splits = [split] if split else ["test", "valid", "train"]
    for sp in splits:
        try:
            ds = build_dataset(cfg, sp)
        except Exception as e:          # hydra wraps the dataset's own error
            print(f"split {sp}: no dataset ({type(e).__name__}: {str(e)[:120]})")
            continue
        idx = np.flatnonzero(ds.df["cloud3d:geostationary_id"].to_numpy() == slot)
        if idx.size:
            break
    else:
        print(f"no FDL tile of {slot} in the run's dataset: no CloudSat score")
        return None, []
    T = src.transform
    r0, _, c0, _ = window
    rows, cloudsat_tracks = [], []
    for i, s in zip(idx, ds.__getitems__(idx.tolist())):
        gt = ds.df.iloc[i]["stac:geotransform"]
        row0, col0 = round((gt[3] - T.f) / T.e), round((gt[0] - T.c) / T.a)
        ys, xs = real_track(torch.as_tensor(s["overpass_mask"]), s["raw_W"])
        y, x = row0 + ys - r0, col0 + xs - c0           # canvas coordinates
        target = s["target"][s["channel_names"].index(name)][:, :len(ys)]   # [L, n] normalized
        cloudsat_tracks.append((y, x, target))
        inside = (y >= 0) & (y < cover.shape[0]) & (x >= 0) & (x < cover.shape[1])
        inside[inside] = cover[y[inside], x[inside]]
        entry = {"sample_id": int(s["sample_id"]), "split": sp, "raw_W": int(s["raw_W"]),
                 "n_cols": int(inside.sum())}
        if inside.any():
            cy, cx = y[inside], x[inside]
            ny, nx = nn_idx[0][cy, cx], nn_idx[1][cy, cx]   # nearest painted column
            pred = np.asarray(acc[ny, nx, ch, :]) / np.asarray(hits[ny, nx])[:, None]
            tgt = target[:, inside].T                                # [n, L] normalized
            entry["mae_dec"] = float(np.abs(to_display(pred, name) - to_display(tgt, name)).mean())
            entry["hit"] = float((np.asarray(hits[cy, cx]) > 0).mean())
        rows.append(entry)
    n = sum(e["n_cols"] for e in rows)
    if n:
        mae = sum(e["mae_dec"] * e["n_cols"] for e in rows if e["n_cols"]) / n
        hit = sum(e["hit"] * e["n_cols"] for e in rows if e["n_cols"]) / n
        print(f"CloudSat: {len(rows)} FDL tiles ({rows[0]['split']}), {n} track columns inside the "
              f"tiles | MAE {mae:.3f} decades | {hit:.0%} painted directly")
    return {"tiles": rows, "n_cols": n, "mae_dec": mae if n else None,
            "hit": hit if n else None}, cloudsat_tracks


def _deg(v, hemi):
    """5 -> 5°E with hemi "EW"; 0 -> 0°."""
    return f"{abs(v):g}°{'' if v == 0 else hemi[0] if v > 0 else hemi[1]}"


def graticule(ax, lon, lat, labels=True):
    """Lon / lat lines over a native-grid image, as contours: they curve on the geos grid."""
    span = max(np.nanmax(lat) - np.nanmin(lat), np.nanmax(lon) - np.nanmin(lon))
    step = 10 if span > 40 else 5 if span > 12 else 2
    stroke = [patheffects.withStroke(linewidth=2, foreground="k")]
    for field, hemi in ((lon, "EW"), (lat, "NS")):
        levels = np.arange(np.floor(np.nanmin(field) / step) * step, np.nanmax(field) + step, step)
        cs = ax.contour(np.ma.masked_invalid(field), levels=levels, colors="w", linewidths=0.6,
                        linestyles="--", alpha=0.8)
        if labels:
            for t in ax.clabel(cs, fmt=lambda v, hemi=hemi: _deg(v, hemi), fontsize=8):
                t.set_path_effects(stroke)


def scale_bar(ax, lon, lat):
    """Ground-distance bar, bottom right, exact along the row it is drawn on."""
    h, w = lon.shape
    y = int(0.93 * h)
    xs = np.flatnonzero(np.isfinite(lon[y]))
    if xs.size < 2:
        return
    xa, xb = xs[int(0.6 * (xs.size - 1))], xs[-1]
    dist_m = Geod(ellps="WGS84").inv(lon[y, xa], lat[y, xa], lon[y, xb], lat[y, xb])[2]
    km_per_px = dist_m / 1e3 / (xb - xa)
    nice = [v for v in (25, 50, 100, 200, 250, 500, 1000, 2000) if v <= 0.2 * w * km_per_px]
    km = nice[-1] if nice else 25
    bar = AnchoredSizeBar(ax.transData, km / km_per_px, f"{km} km", "lower right", pad=0.5,
                          sep=4, color="w", frameon=True, size_vertical=max(1.0, h / 200),
                          fontproperties=FontProperties(size=9))
    bar.patch.set(facecolor="k", alpha=0.45, edgecolor="none")
    ax.add_artist(bar)


def overpass(cloudsat_tracks, cover, nn_idx, acc, hits, ch):
    """The slot's FDL tracks merged into one overpass, south to north -> (ys, xs, measured [L, n],
    generated [L, n] normalized, painted [n]), or None.
    """
    h, w = cover.shape
    cols, dup = {}, 0.0
    for y, x, tgt in cloudsat_tracks:
        for k in range(len(y)):
            if 0 <= y[k] < h and 0 <= x[k] < w and cover[y[k], x[k]]:
                key = (int(y[k]), int(x[k]))
                if key in cols:
                    dup = max(dup, float(np.abs(cols[key] - tgt[:, k]).max()))
                else:
                    cols[key] = tgt[:, k]
    if not cols:
        return None
    ys, xs = np.array([k[0] for k in cols]), np.array([k[1] for k in cols])
    # +1 when x grows southwards: going north, the larger x of a row comes first
    lean = float(np.nan_to_num(np.sign(np.corrcoef(ys, xs)[0, 1]), nan=1.0))
    order = np.lexsort((-lean * xs, -ys))                # south first, then along the track
    ys, xs = ys[order], xs[order]
    meas = np.stack([cols[(a, b)] for a, b in zip(ys, xs)], axis=1)
    ny, nx = nn_idx[0][ys, xs], nn_idx[1][ys, xs]        # nearest painted column
    gen = (np.asarray(acc[ny, nx, ch, :]) / np.asarray(hits[ny, nx])[:, None]).T
    painted = np.asarray(hits[ys, xs]) > 0
    print(f"overpass: {len(ys)} columns inside the tiles | duplicate pixels differ by "
          f"<= {dup:.1e}")
    return ys, xs, meas, gen, painted


def curtain_figure(path, ov, lat, name, title, model_name="full-disk FM"):
    """Measured vs reconstructed curtain along the whole overpass, plus their IWP."""
    ys, xs, meas, gen, painted = ov
    lo, hi = bounds(name)
    m_disp, g_disp = to_display(meas, name), to_display(gen, name)
    mae = float(np.abs(m_disp - g_disp).mean())
    n_lv, n = meas.shape
    alt = level_altitudes_km(n_lv)                       # index 0 = top
    partial = not painted.all()                          # a curtain sweep, not a dense prediction
    fig, axes = plt.subplots(3, 1, figsize=(18, 9), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [1, 1, 0.8]})
    for ax, c, t in ((axes[0], m_disp, "CloudSat 2C-ICE, measured"),
                     (axes[1], g_disp, f"{model_name}"
                      + (", generated (nearest painted column)" if partial else ", predicted"))):
        im = ax.imshow(c, cmap=CMAP, vmin=lo, vmax=hi, aspect="auto",
                       interpolation="none")
        ax.set_title(t, fontsize=10, loc="left")
        ticks = np.arange(0, alt.max() + 1e-9, 5)
        ax.set_yticks(np.interp(ticks, alt[::-1], np.arange(n_lv)[::-1]))
        ax.set_yticklabels([f"{k:g}" for k in ticks])
        ax.set_ylabel("altitude (km)")
    add_colorbar(fig, im, list(axes[:2]), name)

    floor, top = 10 ** IWP_V[0], 10 ** IWP_V[1]
    ax = axes[2]
    if partial:
        ax.fill_between(np.arange(n), floor, top, where=painted, step="mid", color="0.9", lw=0,
                        label="painted by a curtain")
    for c, colour, lab in ((m_disp, "k", "CloudSat"), (g_disp, "C3", model_name)):
        ax.semilogy(np.clip(water_path(c[:, :, None], name)[:, 0], floor, None), colour, lw=1,
                    label=lab)
    ax.set_ylim(floor, top)
    ax.set_ylabel("IWP (g m$^{-2}$)")
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    lat_c = np.maximum.accumulate(lat[ys, xs])           # south to north, forced monotone
    step = 2 if np.ptp(lat_c) < 16 else 5
    tl = np.arange(np.ceil(lat_c[0] / step) * step, lat_c[-1] + 1e-9, step)
    ax.set_xticks(np.interp(tl, lat_c, np.arange(n)))
    ax.set_xticklabels([_deg(v, "NS") for v in tl])
    ax.set_xlabel("latitude along the overpass (south to north)")
    fig.suptitle(f"{title} | {n} overpass columns, MAE {mae:.3f} decades"
                 + (f", {painted.mean():.0%} painted directly" if partial else ""))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def finalize(args, cfg, src, slot, window, tiles, out_dir, meta):
    r0, r1, c0, c1 = window
    h, w = r1 - r0, c1 - c0
    acc = np.load(out_dir / "acc.npy", mmap_mode="r")
    hits = np.load(out_dir / "hits.npy", mmap_mode="r")
    name = meta["channel"]
    ch = list(meta["gen_channels"]).index(name)

    iwp = np.full((h, w), np.nan, np.float32)
    top, base = np.full((h, w), np.nan, np.float32), np.full((h, w), np.nan, np.float32)
    for lo in range(0, h, TILE):                         # strips: the volume is GBs
        rows = slice(lo, min(lo + TILE, h))
        vol = column_volume(acc, hits, ch, name, rows)
        iwp[rows] = water_path(vol, name)
        top[rows], base[rows] = cloud_heights(vol, name)  # the topview sets' definition
    # off-disk pixels of --whole-disk limb tiles are predicted (on zeros) but not shown
    refine = meta.get("refine_tiles", [])
    cover = tile_cover((h, w), tiles + refine, window) & np.isfinite(
        src.read(IR108 + 1, window=Window(c0, r0, w, h)))
    painted = np.asarray(hits) > 0
    _, nn_idx = distance_transform_edt(~painted, return_indices=True)
    # every map filled the same way: the nearest painted column (a clear one stays clear)
    fill = lambda m: np.where(cover, m[nn_idx[0], nn_idx[1]], np.nan).astype(np.float32)
    filled, top_f, base_f = fill(iwp), fill(top), fill(base)
    # base to top inclusive, so a one-level cloud is one level deep; gaps between layers count
    thick_f = top_f - base_f + LEVEL_M / 1000
    np.save(out_dir / "iwp_curtains.npy", iwp)
    np.save(out_dir / "iwp_filled.npy", filled)
    np.save(out_dir / "cth_filled.npy", top_f)
    np.save(out_dir / "cbh_filled.npy", base_f)

    seam = seam_ratio(np.log10(1 + filled), tiles, window)
    print(f"seam ratio {seam:.3f} (1 = tile edges invisible) | painted {painted[cover].mean():.1%}"
          f" of the tiled pixels")
    score, cloudsat_tracks = cloudsat_score(cfg, slot, args.split, src, window, nn_idx, cover, acc, hits,
                                   ch, name)
    ov = overpass(cloudsat_tracks, cover, nn_idx, acc, hits, ch) if cloudsat_tracks else None
    summary = {"seam_ratio": seam, "painted_frac": float(painted[cover].mean()),
               "cloudsat": score}
    if refine:
        summary["seam_ratio_refine"] = seam_ratio(np.log10(1 + filled), refine, window)
        print(f"seam ratio over the refine tiles' edges {summary['seam_ratio_refine']:.3f}")
    if ov is not None:
        summary["overpass"] = {"n_cols": len(ov[0]), "painted": float(ov[4].mean()),
                               "mae_dec": float(np.abs(to_display(ov[2], name)
                                                       - to_display(ov[3], name)).mean())}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))

    # scene_rgb takes the normalized bands; NaN (off disk) reads as dark
    bands = np.nan_to_num(src.read(window=Window(c0, r0, w, h)))
    lo, hi = NR_NORM
    refl = 2 * (np.clip(bands[RGB_REFL], lo, hi) - lo) / (hi - lo) - 1
    rgb, scene = scene_rgb(bands[IR108], refl, np.radians(bands[SUNZ]))
    lon, lat = lonlat(src.transform, src.crs, window)
    # where the model has seen training images: the union of every FDL MSG tile, any split
    cov = None
    if getattr(args, "fdl_border", False):
        gts = pd.read_parquet(cfg.data.datasets.test.parquet_path, columns=["stac:geotransform"])
        cov = dataset_coverage(np.stack(gts["stac:geotransform"].to_numpy()), src.transform,
                               (src.height, src.width))[r0:r1, c0:c1] > 0
    cmap = plt.get_cmap(CMAP).copy()
    cmap.set_bad("0.85")                                 # grey = never painted / not tiled
    plt.imsave(out_dir / "iwp_filled.png", log_field(filled, IWP_V[0]), cmap=cmap,
               vmin=IWP_V[0], vmax=IWP_V[1])
    # a dense prediction (every tiled pixel painted) has no curtains-only view to show
    curtains_panel = not painted[cover].all() and not getattr(args, "no_curtains_panel", False)
    panels = ([(iwp, "curtains only")] if curtains_panel else []) + [(filled, "filled")]
    # one strip of panels, a colorbar under each: scene | IWP | cloud top | cloud base | thickness
    n_top = 1 + len(panels)
    n_ax = n_top + 3
    fig, all_axes = plt.subplots(1, n_ax, figsize=(6.5 * n_ax, 6.5 * h / w + 1.6),
                                 constrained_layout=True)
    axes, hax = list(all_axes[:n_top]), list(all_axes[n_top:])
    axes[0].imshow(rgb, interpolation="antialiased")
    for y, x, _ in cloudsat_tracks:                     # the canvas part of each track only
        on = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        axes[0].plot(x[on], y[on], "r.", ms=0.5)
    scene = ("natural-colour RGB (R 1.6, G 0.8, B 0.6 um)" if scene.startswith("RGB")
             else "10.8 um IR (night)")
    axes[0].set_title(f"{slot.split('-')[0]} {scan_end_time(slot):%Y-%m-%d %H:%M} UTC, "
                      f"CloudSat in red\n{scene}"
                      + ("\nblack line: FDL dataset coverage" if cov is not None else ""))
    below = dict(location="bottom", fraction=0.05, pad=0.02)
    hidden = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap), ax=axes[0], **below)
    hidden.ax.set_visible(False)
    decades = np.arange(IWP_V[0], IWP_V[1] + 1)
    for ax, (f, title) in zip(axes[1:], panels):
        im = ax.imshow(log_field(f, IWP_V[0]), cmap=cmap, vmin=IWP_V[0], vmax=IWP_V[1],
                       interpolation="antialiased")
        ax.set_title(f"IWP, {title}" if len(panels) > 1 else "IWP")
        cb = fig.colorbar(im, ax=ax, label="IWP (g m$^{-2}$)", **below)
        cb.set_ticks(decades)
        cb.set_ticklabels([f"$10^{{{d:g}}}$" for d in decades])
    # ice cloud only: 2C-ICE has no ice below the freezing level, so CBH is the ice base
    for ax, f, title, cm, (vmin, vmax) in (
            (hax[0], top_f, "cloud-top height", "viridis", HEIGHT_V),
            (hax[1], base_f, "cloud-base height", "viridis", HEIGHT_V),
            (hax[2], thick_f, "cloud thickness (base to top)", "magma", THICK_V)):
        cm = plt.get_cmap(cm).copy()
        cm.set_bad("w")                  # white = clear column / not tiled (both maps start dark)
        imh = ax.imshow(np.ma.masked_invalid(f), cmap=cm, vmin=vmin, vmax=vmax,
                        interpolation="antialiased")
        ax.set_title(f"{title}, white = clear")
        fig.colorbar(imh, ax=ax, label="km", **below)
    for ax in axes + hax:
        if args.graticule:
            graticule(ax, lon, lat, labels=ax is axes[0])
        if cov is not None and 0 < cov.mean() < 1:      # black with a white halo: on every map
            cs = ax.contour(cov, levels=[0.5], colors="k", linewidths=1.2)
            cs.set(path_effects=[patheffects.withStroke(linewidth=3, foreground="w")])
        ax.set_xlim(-0.5, w - 0.5)
        ax.set_ylim(h - 0.5, -0.5)
        ax.set_xticks([]); ax.set_yticks([])
    scale_bar(axes[0], lon, lat)
    # meta may carry a label; else describe the sweep
    run = meta.get("label") or (
        f"CloudWeaver: {len(tiles)} tiles, stride {args.stride}, "
        f"{args.n_curtains} curtains/tile, "
        f"{'overlap as context' if meta['context'] else 'independent tiles'}")
    fig.suptitle(f"{run} | seam ratio {seam:.2f}")
    fig.savefig(out_dir / "overview.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out_dir / 'overview.png'}")
    if ov is not None:
        curtain_figure(out_dir / "curtain.png", ov, lat, name, run,
                       meta.get("model_name", "full-disk FM"))
        print(f"wrote {out_dir / 'curtain.png'}")


def check_extendable(prev_dir, meta, stride):
    """Refuse to extend a run that is unfinished, made otherwise, or not on the new tile grid."""
    prev = json.loads((prev_dir / "meta.json").read_text())
    diff = [k for k in EXTEND_KEYS if prev.get(k) != meta.get(k)]
    if diff:
        raise SystemExit(f"--extend-from {prev_dir} was made with other {diff}")
    n_waves = sum(len(tile_waves([tuple(t) for t in ts], stride))
                  for ts in (prev["tiles"], prev.get("refine_tiles")) if ts)
    if json.loads((prev_dir / "progress.json").read_text())["done_waves"] < n_waves:
        raise SystemExit(f"--extend-from {prev_dir} is unfinished: resume it first")
    new = {(t[2], t[3]) for t in meta["tiles"]}
    if not {(t[2], t[3]) for t in prev["tiles"]} <= new:
        raise SystemExit(f"--extend-from {prev_dir}: its tiles are not all on the new tile grid")
    pr0, pr1, pc0, pc1 = prev["window"]
    r0, r1, c0, c1 = meta["window"]
    if not (r0 <= pr0 and pr1 <= r1 and c0 <= pc0 and pc1 <= c1):
        raise SystemExit(f"--extend-from {prev_dir}: its canvas is not inside the new one")


def main():
    args = parse_args()
    disk = Path(args.disk)
    src = rasterio.open(disk / "full_disk.tif")
    slot = src.tags()["product_id"]
    window, tiles, refine = plan(args, src)
    out_dir = Path(args.out_dir) if args.out_dir else default_out_dir(args, slot)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    hw_name, hw = load_hardware(args.hardware, device)
    from cloudweaver.train import apply_backends
    apply_backends(hw.get("backends") or {})
    cfg, model, ckpt = load_model(args.ckpt, device,
                                  instance_overrides=OmegaConf.select(hw, "model.instance"),
                                  method=args.sampling_method, steps=args.steps)
    if model.inpainting_prob <= 0:
        raise SystemExit("this checkpoint has no inpainting mask channel: the overlap cannot be "
                         "handed over as context (train with inpainting_prob > 0)")
    names = list(model.gen_channels)
    meta = {"slot": slot, "ckpt": str(ckpt),
            "stride": args.stride, "window": list(window), "max_satz": args.max_satz,
            "whole_disk": args.whole_disk, "n_curtains": args.n_curtains,
            "curtain_sampler": args.curtain_sampler, "curtain_order": args.curtain_order,
            "sampling": {"method": model.method, "steps": model.steps,
                         "last_pass_fp32": model.last_pass_fp32},
            "seed": args.seed, "context": not args.no_overlap_context,
            "tiles": [list(map(int, t)) for t in tiles], "gen_channels": names,
            "channel": args.channel or ("iwc" if "iwc" in names else names[-1]),
            "date_fed": fdl_date(scan_end_time(slot)), "hardware": hw_name,
            "extended_from": str(Path(args.extend_from).resolve()) if args.extend_from else None}
    if refine:
        meta["refine_tiles"] = [list(map(int, t)) for t in refine]
    if args.cond_stride:
        meta["cond_stride"] = args.cond_stride
    if args.extend_from:
        check_extendable(Path(args.extend_from), meta, args.stride)
    meta_f = out_dir / "meta.json"
    if meta_f.exists():
        prev = json.loads(meta_f.read_text())
        diff = [k for k in RESUME_KEYS if prev.get(k) != meta.get(k)]
        if diff:
            raise SystemExit(f"{out_dir} was written with other {diff}: use a new --out-dir")
    meta_f.write_text(json.dumps(meta, indent=1))
    print(f"slot {slot} | "
          f"{model.method} {model.steps} steps | out {out_dir}")

    if not args.finalize_only:
        solve(args, model, cfg, src, slot, window, tiles, out_dir, meta)
    finalize(args, cfg, src, slot, window, tiles, out_dir, meta)


if __name__ == "__main__":
    main()
