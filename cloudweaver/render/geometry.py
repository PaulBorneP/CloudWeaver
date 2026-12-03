"""SEVIRI's viewing geometry for an FDL tile: the geos grid it sits on, each pixel's ground point and line
of sight to the satellite, and the satellite / solar zenith at the time SEVIRI scanned it.

The FDL tiles' own angle bands are not used: the satellite azimuth there is measured from the
sub-satellite point and the solar azimuth is an arccos (`cloudweaver/data/full_disk.py`), and their angles
use the scan *end* time, up to ~3 deg of sun hour angle off. Here the satellite sits at its nominal
position (35,786 km over 0 N, `lon_0` E: the L1.5 grid is resampled to it) and the sun is a direction in
Earth-fixed space at the time each row was scanned (south to north over the 12 min before the file
name's end time).
"""
import os
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import rasterio

from cloudweaver.data.full_disk import scan_end_time

ROOT = Path(__file__).resolve().parents[2]
N_FULL = 3712                               # SEVIRI non-HRV lines
SCAN_MIN = 12.0                             # south-to-north scan, ending at the file name's time


def fdl_dir():
    """The FDL MSG folder (`FDL_DIR`, else `DATA/FDL/finetune/msg`), as the training config reads it."""
    return Path(os.environ.get("FDL_DIR", ROOT / "DATA" / "FDL" / "finetune" / "msg"))


def test_scenes(base=None):
    """The test split's parquet rows; a scene's "row" everywhere in the 3D evaluation is its position here."""
    df = pd.read_parquet(Path(base or fdl_dir()) / "METADATA" / "collection.parquet")
    return df[df["split"] == "test"].reset_index(drop=True)


def observed(r, base=None):
    """The tile's 16 tif bands (FDL storage order, `full_disk.CHANNELS` first), from the loose files or
    the tar shards (`scripts/build_fdl_shards.py`)."""
    base = Path(base or fdl_dir())
    if "shard:file" in r.index:
        with open(base / "SHARDS" / r["shard:file"], "rb") as fh:
            fh.seek(int(r["shard:geo_offset"]))
            buf = fh.read(int(r["shard:geo_size"]))
        with rasterio.MemoryFile(buf) as mem, mem.open() as src:
            return src.read().astype(np.float32)
    with rasterio.open(base / "DATA" / str(r["internal:current_id"]) / "geo_patch.tif") as src:
        return src.read().astype(np.float32)


class Geos:
    """A window of the geos grid (a tile) and the ellipsoid it sits on. Pixel (i, j) has its corner at
    (x0 + j dx, y0 + i dy) and its centre half a pixel further; `ij` may be fractional."""

    def __init__(self, crs, x0, dx, y0, dy, slot):
        crs = pyproj.CRS.from_user_input(crs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = crs.to_dict()
        self.a = p["a"]
        self.b = p["b"] if "b" in p else self.a * (1 - 1 / p["rf"])
        self.h, self.lon0 = p["h"], p.get("lon_0", 0.0)
        ell = f"+a={self.a} +b={self.b}"
        geos = f"+proj=geos +h={self.h} +lon_0={self.lon0} +sweep=y {ell} +units=m"
        ll, xyz = f"+proj=lonlat {ell}", f"+proj=geocent {ell} +units=m"
        T = pyproj.Transformer.from_crs
        self.geos2ll = T(geos, ll, always_xy=True)
        self.ll2xyz = T(ll, xyz, always_xy=True)
        self.xyz2ll = T(xyz, ll, always_xy=True)
        self.x0, self.dx, self.y0, self.dy = x0, dx, y0, dy
        self.sat = np.array([(self.a + self.h) * np.cos(np.radians(self.lon0)),
                             (self.a + self.h) * np.sin(np.radians(self.lon0)), 0.0])
        self.t_end = scan_end_time(slot)
        # full-disk row of the window's top edge (the disk is N_FULL lines centred on y = 0)
        self.row_full0 = N_FULL / 2 - self.y0 / abs(self.dy)

    @classmethod
    def from_row(cls, r):
        gt = r["stac:geotransform"]
        return cls(r["stac:crs"], gt[0], gt[1], gt[3], gt[5], r["cloud3d:geostationary_id"])

    def ground_ecef(self, i, j, alt_m=0.0):
        """Pixel coordinates (row, col, fractional) -> ECEF [m] at `alt_m` above the ellipsoid."""
        lon, lat = self.lonlat(i, j)
        x, y, z = self.ll2xyz.transform(lon, lat, np.broadcast_to(alt_m, np.shape(lon)))
        return np.stack([x, y, z], -1)

    def lonlat(self, i, j):
        return self.geos2ll.transform(self.x0 + np.asarray(j) * self.dx,
                                      self.y0 + np.asarray(i) * self.dy)

    def ecef_to_pixel(self, xyz):
        """ECEF [m] -> (row, col) of the ground pixel beneath, and altitude [m]."""
        lon, lat, alt = self.xyz2ll.transform(xyz[..., 0], xyz[..., 1], xyz[..., 2])
        x, y = self.geos2ll.transform(lon, lat, direction="INVERSE")
        return (y - self.y0) / self.dy, (x - self.x0) / self.dx, alt

    def scan_time(self, i):
        """UTC at which SEVIRI scanned tile row `i` (south to north over SCAN_MIN)."""
        return self.t_end - timedelta(minutes=SCAN_MIN * (self.row_full0 + i) / N_FULL)


def sun_ecef(t):
    """Unit vector Earth -> Sun in ECEF at UTC `t`."""
    from pyorbital.astronomy import gmst, sun_ra_dec
    t = np.datetime64(t)
    ra, dec = sun_ra_dec(t)
    h = ra - gmst(t)
    return np.array([np.cos(dec) * np.cos(h), np.cos(dec) * np.sin(h), np.sin(dec)])


def angle_maps(geo, H=256, W=256):
    """Satellite and solar zenith [deg] at every pixel centre, from the exact vectors; and the latitude."""
    i, j = np.meshgrid(np.arange(H) + 0.5, np.arange(W) + 0.5, indexing="ij")
    g = geo.ground_ecef(i, j)
    lon, lat = geo.lonlat(i, j)
    lo, la = np.radians(lon), np.radians(lat)
    up = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    los = geo.sat - g
    satz = np.degrees(np.arccos((los * up).sum(-1) / np.linalg.norm(los, axis=-1)))
    sunz = np.empty_like(satz)
    for k in range(H):                             # the scan time moves row by row
        sunz[k] = np.degrees(np.arccos(up[k] @ sun_ecef(geo.scan_time(k + 0.5))))
    return satz, sunz, lat
