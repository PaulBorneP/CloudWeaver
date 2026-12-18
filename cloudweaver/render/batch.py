"""6.2 um renders (`wv62.render`) of every scene of a volume folder, resumable.

    cloudweaver render --stage era5   --vol-dir <volumes> [--cache DIR]          # needs internet
    cloudweaver render --stage render --vol-dir <volumes> --out <renders> [--rank r --world n]

`--vol-dir` holds a folder per source (`SOURCES`) of `<row>.npz` volumes (`cloudweaver volumes`);
`row` is the scene's position in the test split.
* era5: each scene's ERA5 crop (`<cache>/era5_<sample id>.npz`), in time order so scenes share
  the hours read (the zarr chunks are global).
* render: clear sky once per scene, then one cloudy run per source -> `<out>/<sample id>.npz`
  (`obs`, `sim`, `ren_<source>`, `iwp_<source>`). Rendered sources are skipped (unless
  `--redo-newer-than`). ~2.2 s per scene on 16 cores.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cloudweaver.render import wv62
from cloudweaver.render.geometry import ROOT, Geos, fdl_dir, observed, test_scenes

# source -> its folder in --vol-dir: the ablation's rows
SOURCES = {"NN": "random_nn",               # Random + S + NN: the method
           "TV": "random_tv",               # Variational (TV-L1) completion
           "BIL": "random_bilinear",        # bilinear completion
           "RANDI": "random_indep",         # Random + I (200 independent curtains), NN
           "PAR": "parallel",               # Parallel + I
           "CRISS": "crisscross"}           # Criss-cross + S


def volume_file(vol_dir, name, row):
    f = Path(vol_dir) / SOURCES[name] / f"{row}.npz"
    return f if f.exists() else None


def rows_of(vol_dir, limit=None, rows_csv=None, base=None):
    if rows_csv:
        df = pd.read_csv(rows_csv)
        got = test_scenes(base)["internal:current_id"].iloc[df["row"].to_numpy()].to_numpy()
        assert (got == df["sample_id"].to_numpy()).all(), "csv sample_id != the test split's row"
        return sorted(df["row"].astype(int))[:limit]
    return sorted(int(f.stem) for f in (Path(vol_dir) / "inputs").glob("*.npz"))[:limit]


def tile_geometry(r):
    geo = Geos.from_row(r)
    i, j = np.meshgrid(np.arange(256) + 0.5, np.arange(256) + 0.5, indexing="ij")
    lon, lat = geo.lonlat(i, j)
    return lat, lon, geo.scan_time(256 / 2)


_HOURS = {}                                                   # hour -> {var: global field}


def global_hour(ds, h):
    """Every ERA5 field `wv62.era5_crop` reads, whole globe, at the hour `h` (~0.5 GB; the last 4 kept)."""
    if h not in _HOURS:
        if len(_HOURS) >= 4:
            _HOURS.pop(next(iter(_HOURS)))
        names = wv62.LEVEL_VARS + wv62.SFC_VARS
        with ThreadPoolExecutor(len(names)) as pool:          # one chunk (all levels) per variable
            _HOURS[h] = dict(zip(names, pool.map(lambda v: ds[v].sel(time=h).values, names)))
    return _HOURS[h]


def stage_era5(args, rows):
    test = test_scenes(args.fdl_dir)
    todo = []
    for row in rows:
        r = test.iloc[row]
        f = Path(args.cache) / f"era5_{int(r['internal:current_id'])}.npz"
        if not f.exists():
            lat, lon, t = tile_geometry(r)
            todo.append((pd.Timestamp(t), row, f, lat, lon))
    todo.sort(key=lambda x: x[0])
    n = len(todo)                     # contiguous in time, so a rank's scenes keep sharing hours
    todo = todo[args.rank * n // args.world:(args.rank + 1) * n // args.world]
    failed = []
    for k, (t, row, f, lat, lon) in enumerate(todo, 1):
        try:
            crop, la, lo = wv62.era5_crop(lat, lon, t, hour_fields=global_hour)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, lat=la, lon=lo, **crop)
        except Exception as e:                                # network blips: reported, rerun
            failed.append(row)
            print(f"row {row}: {e!r}", flush=True)
        if k % 25 == 0:
            print(f"era5 {k}/{len(todo)}", flush=True)
    print(f"era5 done, {len(failed)} failed: {failed}")


def stage_render(args, rows):
    test = test_scenes(args.fdl_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    opts = wv62.RttovOptions(rttov=args.rttov, threads=args.threads, iwc_min=args.iwc_min)
    redo_after = pd.Timestamp(args.redo_newer_than).timestamp() if args.redo_newer_than else None
    missing_era5 = 0
    for row in rows[args.rank::args.world]:
        r = test.iloc[row]
        sid = int(r["internal:current_id"])
        f = out / f"{sid}.npz"
        old = dict(np.load(f)) if f.exists() else {}
        files = {n: volume_file(args.vol_dir, n, row) for n in SOURCES
                 if args.sources is None or n in args.sources}

        def stale(n, v):                                         # sent again since it was rendered
            if redo_after is None or v.stat().st_mtime <= redo_after:
                return False
            return float(old.get(f"vol_mtime_{n}", 0.0)) < v.stat().st_mtime

        need = [n for n, v in files.items() if v is not None and (f"ren_{n}" not in old or stale(n, v))]
        if not need:
            continue
        era5 = Path(args.cache) / f"era5_{sid}.npz"
        if not era5.exists():                                    # not fetched yet: next pass
            missing_era5 += 1
            continue
        vols = {n: wv62.log10_iwc(np.load(files[n])["iwc"]) for n in need}
        try:
            s = wv62.render(Geos.from_row(r), observed(r, args.fdl_dir), int(r["cloud3d:geostationary_id"][3]),
                            era5, opts, vols, old.get("sim"))
            stamp = {f"vol_mtime_{n}": np.float64(files[n].stat().st_mtime) for n in need}
            np.savez(f, **{**old, **s, **stamp})
        except Exception as e:                                   # one bad scene must not stop 1000
            print(f"row {row}: FAILED {e!r}", flush=True)
    print(f"pass done; {missing_era5} scenes wait for their ERA5 crop", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["era5", "render"], required=True)
    p.add_argument("--vol-dir", required=True)
    p.add_argument("--out", default=None, help="render: the scene files' folder")
    p.add_argument("--cache", default=str(ROOT / "DATA" / "era5_wv62"), help="the ERA5 crops")
    p.add_argument("--fdl-dir", default=None, help="the FDL MSG folder (default: FDL_DIR)")
    p.add_argument("--rows-csv", default=None, help="rows (and their `sample_id`, checked) instead of inputs/")
    p.add_argument("--limit", type=int, default=None, help="first N rows (smoke test)")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--sources", nargs="*", default=None, choices=list(SOURCES),
                   help="render: only these (default: every source with a volume file)")
    p.add_argument("--redo-newer-than", default=None,
                   help="render: re-render a source whose volume file is newer than this (e.g. 2026-10-28T12:00)")
    p.add_argument("--iwc-min", type=float, default=1e-5)
    p.add_argument("--rttov", default=str(Path.home() / "rttov" / "rttov132"))
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    args.fdl_dir = args.fdl_dir or fdl_dir()
    if args.stage == "render" and args.out is None:
        p.error("--stage render needs --out")
    rows = rows_of(args.vol_dir, args.limit, args.rows_csv, args.fdl_dir)
    {"era5": stage_era5, "render": stage_render}[args.stage](args, rows)


if __name__ == "__main__":
    main()
