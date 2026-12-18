"""Download one SEVIRI full disk and write it in the FDL `geo_patch.tif` format (each step skipped
if its output exists):

1. download the Level 1.5 native file from the EUMETSAT Data Store (`eumdac`; `EUMDAC_KEY` /
   `EUMDAC_SECRET` in `.env` or the environment, https://api.eumetsat.int/api-key/);
2. convert it to `full_disk.tif`: 3712 x 3712, 16 float32 bands in FDL order, NaN off the disk,
   on the FDL tiles' geos grid (`cloudweaver/data/full_disk.py`);
3. check: every FDL tile of the slot, cut out of the full disk, against the tile (`check.json`).

The default slot (MSG4 2018-11-30 12:42) is the paper's figure; it has 8 test tiles.

    python scripts/fdl_full_disk.py                                   # default slot
    python scripts/fdl_full_disk.py --time 2020-07-31T13:42           # nearest slot

Needs the `fulldisk` extra (satpy, eumdac).
"""

import pyrootutils

root = pyrootutils.setup_root(__file__, indicator=[".git", ".env"], pythonpath=True, dotenv=True)

import argparse
import json
import os
import shutil
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

from cloudweaver.data.fdl_dataset import _read
from cloudweaver.data.full_disk import BANDS, CHANNELS, angle_bands, scan_end_time

COLLECTION = "EO:EUM:DAT:MSG:HRSEVIRI"
DEFAULT_SLOT = "MSG4-SEVI-MSG15-0100-NA-20181130124242.828000000Z-NA"  # the paper's full-disk figure
# per-band match tolerance: the FDL tiles are stored to ~3e-3 (K, %, deg)
TOL = {"channel": 5e-3, "angle": 1e-2}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--slot", default=None, help=f"Data Store product id (default {DEFAULT_SLOT})")
    g.add_argument("--time", default=None,
                   help="UTC time, ISO format: the slot whose scan ends nearest to it")
    p.add_argument("--fdl-dir", default=os.environ.get("FDL_DIR",
                                                       str(root / "DATA" / "FDL" / "finetune" / "msg")),
                   help="the FDL MSG folder, for --check against its tiles of the same slot")
    p.add_argument("--out-dir", default=None, help="default: DATA/full_disk/<slot>")
    p.add_argument("--overwrite", action="store_true", help="re-convert an existing full_disk.tif")
    p.add_argument("--no-check", action="store_true")
    return p.parse_args()


def datastore():
    import eumdac
    key, secret = os.environ.get("EUMDAC_KEY"), os.environ.get("EUMDAC_SECRET")
    if not (key and secret):
        raise SystemExit("EUMDAC_KEY / EUMDAC_SECRET are not set: put your EUMETSAT Data Store "
                         "API key (https://api.eumetsat.int/api-key/) in .env")
    return eumdac.DataStore(eumdac.AccessToken((key, secret)))


def nearest_slot(time):
    """Product id of the full disk whose scan ends nearest to `time` (a 15 min repeat cycle)."""
    coll = datastore().get_collection(COLLECTION)
    found = [str(p) for p in coll.search(dtstart=time - timedelta(minutes=15),
                                         dtend=time + timedelta(minutes=15))]
    if not found:
        raise SystemExit(f"no {COLLECTION} product within 15 min of {time}")
    return min(found, key=lambda pid: abs(scan_end_time(pid) - time))


def download(slot, out_dir):
    nat = out_dir / f"{slot}.nat"
    if nat.exists():
        return nat
    product = datastore().get_product(collection_id=COLLECTION, product_id=slot)
    entry = [e for e in product.entries if e.endswith(".nat")]
    if len(entry) != 1:
        raise SystemExit(f"{slot}: expected one .nat entry, got {list(product.entries)}")
    print(f"downloading {entry[0]} ...")
    tmp = nat.with_suffix(".part")
    with product.open(entry=entry[0]) as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst)
    os.replace(tmp, nat)                        # an interrupted download never looks complete
    print(f"  {nat.stat().st_size / 1e6:.0f} MB")
    return nat


def convert(nat, slot, tif):
    """Native file -> full_disk.tif, 16 bands in `BANDS` order."""
    from satpy import Scene
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # satpy/dask/pyproj chatter, not data problems
        scn = Scene(filenames=[str(nat)], reader="seviri_l1b_native")
        scn.load(CHANNELS, upper_right_corner="NE")
        area = scn[CHANNELS[0]].attrs["area"]
        if any(scn[c].attrs["area"] != area for c in CHANNELS):
            raise SystemExit("the 11 channels are not on one grid")
        data = np.stack([scn[c].values for c in CHANNELS]).astype(np.float32)
        lon, lat = area.get_lonlats()
    lon = np.where(np.isfinite(lon) & (np.abs(lon) <= 180), lon, np.nan)
    lat = np.where(np.isfinite(lat) & (np.abs(lat) <= 90), lat, np.nan)
    # north up, east right (checked)
    mid = data.shape[1] // 2
    if not (lat[mid - 100, mid] > lat[mid + 100, mid] and lon[mid, mid + 100] > lon[mid, mid - 100]):
        raise SystemExit("the loaded disk is not north-up / east-right")

    t_end = scan_end_time(slot)
    bands = np.concatenate([data, angle_bands(lat, lon, t_end),
                            np.zeros((1, *data.shape[1:]), np.float32)])
    x0, x1, y0, y1 = (min(area.area_extent[0], area.area_extent[2]),
                      max(area.area_extent[0], area.area_extent[2]),
                      min(area.area_extent[1], area.area_extent[3]),
                      max(area.area_extent[1], area.area_extent[3]))
    transform = Affine((x1 - x0) / area.width, 0.0, x0, 0.0, -(y1 - y0) / area.height, y1)
    profile = dict(driver="GTiff", dtype="float32", count=len(BANDS), height=area.height,
                   width=area.width, crs=rasterio.crs.CRS.from_wkt(area.crs.to_wkt()),
                   transform=transform, compress="zstd", tiled=True, blockxsize=256,
                   blockysize=256, nodata=None)
    tmp = tif.with_suffix(".part.tif")
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(bands)
        for i, name in enumerate(BANDS):
            dst.set_band_description(i + 1, name)
        dst.update_tags(product_id=slot, scan_end_utc=t_end.isoformat(),
                        source="scripts/fdl_full_disk.py (satpy seviri_l1b_native)")
    os.replace(tmp, tif)
    on_disk = np.isfinite(bands[: len(CHANNELS)]).all(0)
    print(f"wrote {tif}: {area.height} x {area.width}, {on_disk.mean():.1%} of pixels on the disk")


def check(tif, slot, fdl_dir):
    """Cut every FDL tile of `slot` out of the full disk and compare -> per-tile rows (or None)."""
    base = Path(fdl_dir)
    parquet = base / "METADATA" / "collection.parquet"
    if not parquet.exists():
        print(f"no {parquet}: skipping the check")
        return None
    df = pd.read_parquet(parquet)
    df = df[df["cloud3d:geostationary_id"] == slot]
    if df.empty:
        print(f"no FDL tile of {slot} in {parquet}: nothing to check against")
        return None
    sharded = "shard:file" in df.columns
    rows = []
    with rasterio.open(tif) as fd:
        T = fd.transform
        for _, r in df.iterrows():
            gt = r["stac:geotransform"]                 # GDAL order: x0, dx, 0, y0, 0, dy
            col, row = (gt[0] - T.c) / T.a, (gt[3] - T.f) / T.e
            off = max(abs(col - round(col)), abs(row - round(row)))
            entry = {"sample_id": int(r["internal:current_id"]), "split": r["split"],
                     "row0": int(round(row)), "col0": int(round(col)), "grid_offset_px": off,
                     "dx_ratio": gt[1] / T.a}
            if off > 1e-2:
                entry["match"] = False
                rows.append(entry)
                continue
            ours = fd.read(window=Window(entry["col0"], entry["row0"], 256, 256)).astype(np.float64)
            src = ((str(base / "SHARDS" / r["shard:file"]), int(r["shard:geo_offset"]),
                    int(r["shard:geo_size"])) if sharded
                   else str(base / "DATA" / str(r["internal:current_id"]) / "geo_patch.tif"))
            fdl = _read((src, list(range(1, 16)))).astype(np.float64)
            diff = np.abs(ours[:15] - fdl)
            entry["max_abs_diff"] = {BANDS[b]: float(np.nanmax(diff[b])) for b in range(15)}
            entry["nan_mismatch"] = int((np.isnan(ours[:15]) != np.isnan(fdl)).sum())
            entry["match"] = bool(
                entry["nan_mismatch"] == 0
                and all(entry["max_abs_diff"][c] < TOL["channel"] for c in CHANNELS)
                and all(entry["max_abs_diff"][a] < TOL["angle"] for a in BANDS[11:15]))
            rows.append(entry)

    print(f"\ncheck against {len(rows)} FDL tile(s) of {slot}  (max |full disk - FDL tile|)")
    short = [c.replace("_", "") for c in CHANNELS] + ["satz", "sata", "sunz", "suna"]
    print(f"{'id':>7} {'split':>10} {'row0':>5} {'col0':>5} {'off px':>7} "
          + " ".join(f"{s:>7}" for s in short) + "  match")
    for e in rows:
        vals = (" ".join(f"{e['max_abs_diff'][b]:7.1e}" for b in BANDS[:15])
                if "max_abs_diff" in e else "(not on the full-disk grid)")
        print(f"{e['sample_id']:>7} {e['split']:>10} {e['row0']:>5} {e['col0']:>5} "
              f"{e['grid_offset_px']:7.1e} {vals}  {e['match']}")
    return rows


def main():
    args = parse_args()
    if args.time is not None:
        slot = nearest_slot(datetime.fromisoformat(args.time))
    else:
        slot = args.slot or DEFAULT_SLOT
    out_dir = Path(args.out_dir) if args.out_dir else root / "DATA" / "full_disk" / slot
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"slot {slot} (scan end {scan_end_time(slot)} UTC) -> {out_dir}")

    tif = out_dir / "full_disk.tif"
    if args.overwrite or not tif.exists():
        convert(download(slot, out_dir), slot, tif)
    else:
        print(f"{tif} exists (--overwrite to redo it)")
    if not args.no_check:
        rows = check(tif, slot, args.fdl_dir)
        if rows is not None:
            (out_dir / "check.json").write_text(json.dumps(rows, indent=1))
            n_ok = sum(e["match"] for e in rows)
            print(f"\n{n_ok}/{len(rows)} tiles match within {TOL}")


if __name__ == "__main__":
    main()
