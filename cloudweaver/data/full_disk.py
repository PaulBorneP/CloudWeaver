"""The SEVIRI full disk in the FDL `geo_patch.tif` format, and its tiling into model inputs.

An FDL MSG sample is a 256 x 256 crop of the native 3 km grid, so a full disk in the same format
holds every tile of its slot (`scripts/fdl_full_disk.py --check` compares them):
- pixels: satpy's `seviri_l1b_native`, default calibration, the 11 non-HRV channels in satpy's
  alphabetical order (`CHANNELS`), north up;
- angles (bands 11-14): FDL's own formulas at the scan end time, one time per patch;
- time channels: `fdl_date` reproduces the dataset's `stac:time_start`, which is the scan end
  read as Paris local time (1-2 h early);
- band 15 (the overpass mask) is zero: the curtain probe draws its own.
"""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from cloudweaver.data.constants import BAND_MAPPING

# satpy names, in the order the FDL geo_patch.tif stores them (bands 0-10)
CHANNELS = ["IR_016", "IR_039", "IR_087", "IR_097", "IR_108", "IR_120", "IR_134",
            "VIS006", "VIS008", "WV_062", "WV_073"]
ANGLES = ["satellite_zenith_angle", "satellite_azimuth_angle",
          "solar_zenith_angle", "solar_azimuth_angle"]
# band descriptions: what the bands hold (the FDL tifs' descriptions are wrong)
BANDS = CHANNELS + ANGLES + ["overpass_mask"]
IR108 = CHANNELS.index("IR_108")            # 10.8 um window BT, for display
RGB_REFL = [CHANNELS.index(c) for c in ("VIS006", "VIS008", "IR_016")]  # scene_rgb's REFL order
SATZ = len(CHANNELS) + ANGLES.index("satellite_zenith_angle")
SUNZ = len(CHANNELS) + ANGLES.index("solar_zenith_angle")

TILE = 256                                  # every FDL sample, and the conditioner's input
# max satellite zenith in any FDL tile: 70.8 deg; full-disk tiles stay within it
MAX_SATZ = 70.0

_PARIS = ZoneInfo("Europe/Paris")


def scan_end_time(product_id):
    """`MSG4-SEVI-MSG15-0100-NA-20200630121243.239000000Z-NA` -> datetime(2020, 6, 30, 12, 12, 43)."""
    return datetime.strptime(product_id.split("-")[5][:14], "%Y%m%d%H%M%S")


def fdl_date(scan_end_utc):
    """The `date` string `FDLDataset` would give a scan ending at `scan_end_utc`: the UTC time read
    as Paris local time, converted to UTC.
    """
    utc = scan_end_utc.replace(tzinfo=_PARIS).astimezone(timezone.utc).replace(tzinfo=None)
    return str(pd.Timestamp(utc))


# ---- FDL's angle formulas (unchanged maths) -----------------------------------------------
def satellite_viewing_angles(lat, lon, sat_lat=0.0, sat_lon=0.0, sat_alt=35_793.0):
    """(zenith, azimuth) in degrees, FDL's formula (spherical Earth; the azimuth is measured from
    the sub-satellite point, as the tiles store it).
    """
    re = 6_371.0
    rgeo = sat_alt + re
    cos_beta = np.cos(np.radians(lat - sat_lat)) * np.cos(np.radians(lon - sat_lon))
    sin_beta = np.sin(np.arccos(cos_beta))
    geo_dist = (rgeo ** 2 + re ** 2 - 2 * rgeo * re * cos_beta) ** 0.5
    zenith = np.degrees(np.arcsin((rgeo * sin_beta) / geo_dist))
    zenith = np.where(geo_dist ** 2 < (rgeo ** 2 - re ** 2), zenith, 180 - zenith)
    x_sat = np.cos(np.radians(lat - sat_lat)) * np.sin(np.radians(lon - sat_lon))
    y_sat = np.sin(np.radians(lat - sat_lat))
    azimuth = np.where(np.isfinite(x_sat), np.degrees(np.arctan2(x_sat, y_sat)) % 360, np.nan)
    return zenith, azimuth


def solar_angles(time, lat, lon):
    """(zenith, azimuth) in degrees at one UTC `time`, FDL's formula (azimuth in [0, 180])."""
    doy = time.timetuple().tm_yday
    hour = time.hour + time.minute / 60 + time.second / 3600
    g = 2.0 * np.pi * doy / 365.0
    decl = (0.006918 - 0.399912 * np.cos(g) - 0.006758 * np.cos(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.070257 * np.sin(g) + 0.000907 * np.sin(2 * g)
            + 0.001480 * np.sin(3 * g))
    e = 2.0 * np.pi * doy / 366.0
    eqt = (0.0072 * np.cos(e) - 0.0528 * np.cos(2 * e) - 0.0012 * np.cos(3 * e)
           - 0.1229 * np.sin(e) - 0.1565 * np.sin(2 * e) - 0.0041 * np.sin(3 * e))
    omega = np.radians((360.0 / 24.0) * (hour + lon / 15.0 + eqt - 12.0))
    lat_r = np.radians(lat)
    sunh = np.sin(decl) * np.sin(lat_r) + np.cos(decl) * np.cos(lat_r) * np.cos(omega)
    zenith = np.pi / 2.0 - np.arcsin(np.clip(sunh, -1, 1))
    az = (np.sin(decl) * np.cos(lat_r) - np.cos(decl) * np.sin(lat_r) * np.cos(omega)) / np.cos(
        np.pi / 2.0 - zenith)
    return np.degrees(zenith), np.degrees(np.arccos(np.clip(az, -1, 1)))


def angle_bands(lat, lon, scan_end_utc):
    """[4, H, W] float32 in `ANGLES` order; NaN off the disk (lat/lon not finite)."""
    satz, sata = satellite_viewing_angles(lat, lon)
    sunz, suna = solar_angles(scan_end_utc, lat, lon)
    out = np.stack([satz, sata, sunz, suna]).astype(np.float32)
    out[:, ~(np.isfinite(lat) & np.isfinite(lon))] = np.nan
    return out


# ---- tiles -------------------------------------------------------------------------------------
def tile_sample(bands, date):
    """One [16, TILE, TILE] window of the full-disk tif -> an `FDLDataset` sample without a curtain."""
    img = bands[BAND_MAPPING["MSG"]]
    return {"image": img[:-1].astype(np.float32), "overpass_mask": img[-1].astype(np.float32),
            "date": date, "satellite": "MSG"}


def tile_grid(valid, stride, window=None, partial=False):
    """Tiles of `valid` [H, W] -> [(i, j, row0, col0)] in raster order, every `stride` px of `window`.

    A tile is kept if all its pixels are valid (`partial`: any one).
    """
    H, W = valid.shape
    r0, r1, c0, c1 = window if window is not None else (0, H, 0, W)
    tiles = []
    for i, row in enumerate(range(r0, r1 - TILE + 1, stride)):
        for j, col in enumerate(range(c0, c1 - TILE + 1, stride)):
            v = valid[row:row + TILE, col:col + TILE]
            if v.any() if partial else v.all():
                tiles.append((i, j, row, col))
    return tiles


def dataset_coverage(geotransforms, transform, shape):
    """Number of FDL tiles over each pixel of the full-disk grid -> [H, W] int32."""
    H, W = shape
    gt = np.asarray(geotransforms, dtype=np.float64)
    col0 = np.rint((gt[:, 0] - transform.c) / transform.a).astype(int)
    row0 = np.rint((gt[:, 3] - transform.f) / transform.e).astype(int)
    d = np.zeros((H + 1, W + 1), np.int32)
    for r, c, s in ((row0, col0, 1), (row0 + TILE, col0 + TILE, 1),
                    (row0, col0 + TILE, -1), (row0 + TILE, col0, -1)):
        np.add.at(d, (np.clip(r, 0, H), np.clip(c, 0, W)), s)
    return d.cumsum(0).cumsum(1)[:H, :W].astype(np.int32)


def tile_waves(tiles, stride):
    """Raster-order tiles -> waves solvable together: wave 2i + j.

    With stride >= TILE / 2 a tile overlaps only its 8 neighbours; the earlier four are all in
    earlier waves and no two tiles of a wave overlap, so each tile sees the raster sweep's state.
    """
    if 2 * stride < TILE:
        raise ValueError(f"stride {stride} < TILE/2: tiles two apart would overlap, and the "
                         f"wave schedule assumes they do not")
    waves = {}
    for t in tiles:
        waves.setdefault(2 * t[0] + t[1], []).append(t)
    return [waves[k] for k in sorted(waves)]
