"""A 3D ice field seen in SEVIRI's 6.2 um water-vapour band: RTTOV over ERA5, the ice on the slant path.

At 6.2 um the vapour above hides the surface and the low liquid clouds, which the model does
not generate; what remains is upper-tropospheric humidity and high ice cloud. Per scene (`render`):

* ERA5 (ARCO zarr, 37 levels), linear in time between the two hours around the scan time,
  bilinear to each pixel; cached per scene (`era5_<sample id>.npz`).
* `sim`: clear-sky RTTOV 13.2 brightness temperature, SEVIRI channel 5 of the scene's MSG.
* `ren_<name>`: the same with the volume's ice, Baran 2018 optics, read along each pixel's line
  of sight to the satellite (`slant_columns`); `iwp_<name>`: the ice path along that ray.
* `obs`: the observed 6.2 um band (K), plus the 10.8 um band and the reflectances.

RTTOV is not a dependency: see the README for the build.
"""
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates

from cloudweaver.data.full_disk import CHANNELS, RGB_REFL
from cloudweaver.plotting.style import LEVEL_M, bounds, level_altitudes_km
from cloudweaver.render.geometry import angle_maps

ARCO = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
LEVEL_VARS = ["temperature", "specific_humidity", "geopotential"]
SFC_VARS = ["surface_pressure", "skin_temperature", "2m_temperature", "2m_dewpoint_temperature",
            "land_sea_mask", "geopotential_at_surface"]
CROP_PAD_DEG = 1.0                          # ERA5 kept around the tile's lat / lon box
RTTOV_WV62 = 5                              # SEVIRI channel numbering in the RTTOV coefficients
WN_RANGE = (1500, 1700)                     # cm-1 the channel must sit in
# ERA5 levels kept above the volume (top 19.08 km, ~55-70 hPa)
TOP_HPA = 30.0
ICE_BARAN2018 = 3                           # rttov_const: ice_scheme_baran2018
G = 9.80665


@dataclass
class RttovOptions:
    rttov: str = field(default_factory=lambda: str(Path.home() / "rttov" / "rttov132"))
    threads: int = 8
    iwc_min: float = 1e-5                   # g m^-3; below it, clear sky


# ── ERA5 ────────────────────────────────────────────────────────────────────
def crop_indices(lat, lon):
    """ERA5 0.25 deg grid indices around the pixels -> (lat_idx ascending, lon axis, lon_idx)."""
    lat_idx = np.arange(int((90 - lat.max() - CROP_PAD_DEG) / 0.25),
                        int((90 - lat.min() + CROP_PAD_DEG) / 0.25) + 1)[::-1]
    lon0 = np.floor((lon.min() - CROP_PAD_DEG) / 0.25) * 0.25
    lon_axis = np.arange(lon0, lon.max() + CROP_PAD_DEG + 0.25, 0.25)
    return lat_idx, lon_axis, np.round((lon_axis % 360) / 0.25).astype(int)


def era5_crop(lat, lon, t, hour_fields=None):
    """ERA5 at UTC `t` on the 0.25 deg grid around the pixels -> ({var: [(level,) lat, lon]}, lat, lon).
    `hour_fields(ds, hour)` serves whole hours (`batch.global_hour`); default: read the crop only.
    """
    import xarray as xr
    ds = xr.open_zarr(ARCO, consolidated=True, chunks=None)
    lat_idx, lon_axis, lon_idx = crop_indices(lat, lon)
    h0 = pd.Timestamp(t).floor("h")
    w = (pd.Timestamp(t) - h0) / pd.Timedelta(hours=1)
    out = {}
    for v in LEVEL_VARS + SFC_VARS:
        hours = (h0, h0 + pd.Timedelta(hours=1))
        if hour_fields is None:
            a = [ds[v].sel(time=h).isel(latitude=lat_idx, longitude=lon_idx).values for h in hours]
        else:
            a = [hour_fields(ds, h)[v][..., lat_idx, :][..., lon_idx] for h in hours]
        out[v] = ((1 - w) * a[0] + w * a[1]).astype(np.float32)
    out["level"] = ds.level.values.astype(np.float32)
    return out, 90 - lat_idx * 0.25, lon_axis


def era5_at_pixels(lat, lon, t, cache):
    """ERA5 bilinear at every pixel -> ({var: [N(, level)]}, levels hPa); the crop cached in `cache`."""
    cache = Path(cache)
    z = np.load(cache) if cache.exists() else None
    if z is not None and all(v in z.files for v in LEVEL_VARS + SFC_VARS):
        crop, la, lo = {k: z[k] for k in z.files if k not in ("lat", "lon")}, z["lat"], z["lon"]
    else:
        crop, la, lo = era5_crop(lat, lon, t)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, lat=la, lon=lo, **crop)
    pts = np.stack([lat.ravel(), lon.ravel()], -1)
    out = {}
    for v in LEVEL_VARS + SFC_VARS:
        a = crop[v]
        vals = np.moveaxis(a, 0, -1) if a.ndim == 3 else a              # [lat, lon(, level)]
        out[v] = RegularGridInterpolator((la, lo), vals)(pts)
    return out, crop["level"]


def q_from_dewpoint(td, p_pa):
    """Specific humidity [kg/kg] from dewpoint [K] and pressure [Pa] (Bolton 1980)."""
    tc = td - 273.15
    e = 611.2 * np.exp(17.67 * tc / (tc + 243.5))
    return 0.622 * e / (p_pa - 0.378 * e)


# ── slant path ──────────────────────────────────────────────────────────────
def slant_coords(geo, L, H, W):
    """(fi, fj) [L, H, W]: where pixel (i, j)'s ray to the satellite crosses level l, in tile pixels."""
    i, j = np.meshgrid(np.arange(H) + 0.5, np.arange(W) + 0.5, indexing="ij")
    g = geo.ground_ecef(i, j)                                         # [H, W, 3]
    los = geo.sat - g
    u = los / np.linalg.norm(los, axis=-1, keepdims=True)
    lon, lat = geo.lonlat(i, j)
    lo, la = np.radians(lon), np.radians(lat)
    up = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    cosz = (u * up).sum(-1)
    fi, fj = np.empty((2, L, H, W))
    for l, h in enumerate(level_altitudes_km(L) * 1000):
        s = h / cosz
        for _ in range(2):                    # flat-Earth guess, then correct for the curvature
            fi[l], fj[l], alt = geo.ecef_to_pixel(g + s[..., None] * u)
            s = s + (h - alt) / cosz
    return fi, fj


def slant_columns(geo, vol, H, W, coords=None):
    """`vol` [L, H, W] (level 0 on top) resampled along each pixel's ray (bilinear; 0 outside the tile)."""
    fi, fj = slant_coords(geo, vol.shape[0], H, W) if coords is None else coords
    out = np.zeros_like(vol)
    for l in range(vol.shape[0]):
        out[l] = map_coordinates(vol[l], [fi[l] - 0.5, fj[l] - 0.5], order=1, cval=0.0)
    return out


# ── RTTOV ───────────────────────────────────────────────────────────────────
def _pyrttov(opts):
    sys.path.insert(0, str(Path(opts.rttov) / "wrapper"))
    import pyrttov
    return pyrttov


def _profiles(pyrttov, n, P, T, Q, era, satz, sunz, lat, lon, t):
    prof = pyrttov.Profiles(n, P.shape[1])
    prof.GasUnits = 1                                        # kg/kg over moist air (ERA5's q)
    # RTTOV rejects q <= 1e-11 kg/kg; ERA5 has a few slightly negative values
    Q = np.maximum(Q, 1e-9)
    prof.P, prof.T, prof.Q = (np.ascontiguousarray(a, dtype=np.float64) for a in (P, T, Q))
    ps = era["surface_pressure"]
    prof.S2m = np.stack([ps / 100, era["2m_temperature"],
                         q_from_dewpoint(era["2m_dewpoint_temperature"], ps),
                         np.zeros(n), np.zeros(n), np.full(n, 1e5)], -1)
    prof.Skin = np.column_stack([era["skin_temperature"], np.full(n, 35.0), np.zeros((n, 2)),
                                 np.tile([3.0, 5.0, 15.0, 0.1, 0.3], (n, 1))])
    prof.SurfType = np.stack([np.where(era["land_sea_mask"] > 0.5, 0, 1), np.ones(n)], -1
                             ).astype(np.int32)
    prof.SurfGeom = np.stack([lat, lon, era["geopotential_at_surface"] / G / 1000], -1)
    prof.Angles = np.stack([satz, np.zeros(n), sunz, np.zeros(n)], -1)
    prof.DateTimes = np.tile([t.year, t.month, t.day, t.hour, t.minute, t.second], (n, 1)
                             ).astype(np.int32)
    return prof


def _run(pyrttov, prof, msg_n, opts, cloudy):
    r = pyrttov.Rttov()
    coefs = Path(opts.rttov) / "rtcoef_rttov13"
    r.FileCoef = str(coefs / "rttov13pred54L" / f"rtcoef_msg_{msg_n}_seviri_o3.dat")
    if cloudy:
        r.FileSccld = str(coefs / "cldaer_visir" / f"sccldcoef_msg_{msg_n}_seviri.dat")
        r.Options.AddClouds = True           # pyrttov sets it only for loading, not for the run
    r.Options.AddInterp = True                               # user levels -> the coef's 54
    r.Options.ApplyRegLimits = True
    r.Options.VerboseWrapper = False
    r.Options.Nthreads = opts.threads
    r.Options.NprofsPerCall = 4096
    r.loadInst([RTTOV_WV62])
    wn = r.WaveNumbers[0]
    assert WN_RANGE[0] < wn < WN_RANGE[1], f"channel {RTTOV_WV62} is at {wn:.0f} cm-1"
    r.Profiles = prof
    r.runDirect()
    return r.BtRefl[:, 0].copy()


def rttov_clear(era, levels, satz, sunz, lat, lon, t, msg_n, opts):
    """Clear-sky 6.2 um brightness temperature [N] of the ERA5 columns (TOA first)."""
    pyrttov = _pyrttov(opts)
    n = satz.size
    P = np.tile(levels.astype(np.float64), (n, 1))
    prof = _profiles(pyrttov, n, P, era["temperature"], era["specific_humidity"], era, satz, sunz, lat, lon, t)
    return _run(pyrttov, prof, msg_n, opts, cloudy=False)


def cloudy_levels(era, levels, L):
    """P, T, Q [N, n_top + L + 1]: ERA5's levels down to TOP_HPA, then the volume's layer boundaries
    (heights to pressure through the geopotential, T and q interpolated in log p).
    """
    zb = (np.arange(L + 1)[::-1] - 0.5) * LEVEL_M                    # layer boundaries, m, top first
    top = levels[levels <= TOP_HPA]                                   # 1 ... 30 hPa
    lnp_era = np.log(levels.astype(np.float64))
    z_era = era["geopotential"] / G                                   # [N, 37], decreasing with p
    n = z_era.shape[0]
    P = np.empty((n, top.size + L + 1)); T = np.empty_like(P); Q = np.empty_like(P)
    P[:, :top.size] = top
    # below ERA5's lowest level: log p linear in z, the bottom two levels' scale height
    hs = (z_era[:, -2] - z_era[:, -1]) / (lnp_era[-1] - lnp_era[-2])
    for k in range(n):                                                # z ascending for np.interp
        lnp = np.interp(zb, z_era[k, ::-1], lnp_era[::-1])
        below = zb < z_era[k, -1]
        lnp[below] = lnp_era[-1] + (z_era[k, -1] - zb[below]) / hs[k]
        P[k, top.size:] = np.exp(lnp)
        lnp_all = np.log(P[k])
        T[k] = np.interp(lnp_all, lnp_era, era["temperature"][k])
        Q[k] = np.interp(lnp_all, lnp_era, era["specific_humidity"][k])
    assert (np.diff(P, axis=1) > 0).all(), "user levels must increase in pressure"
    return P, T, Q


def rttov_cloudy(era, levels, iwc, satz, sunz, lat, lon, t, msg_n, opts, ptq=None):
    """6.2 um BT [N] with `iwc` [N, L] (g m^-3, level 0 on top, slanted) as Baran 2018 ice."""
    pyrttov = _pyrttov(opts)
    n, L = iwc.shape
    P, T, Q = cloudy_levels(era, levels, L) if ptq is None else ptq
    top = levels[levels <= TOP_HPA]
    prof = _profiles(pyrttov, n, P, T, Q, era, satz, sunz, lat, lon, t)
    prof.MmrCldAer = False                                            # g m^-3
    cirr = np.zeros_like(P)
    cirr[:, top.size:top.size + L] = np.where(iwc > opts.iwc_min, iwc, 0.0)  # layer i: levels i, i+1
    prof.Cirr = cirr
    prof.Cfrac = (cirr > 0).astype(np.float64)
    prof.IceCloud = np.tile([ICE_BARAN2018, 0], (n, 1)).astype(np.int32)
    return _run(pyrttov, prof, msg_n, opts, cloudy=True)


# ── a scene ─────────────────────────────────────────────────────────────────
def log10_iwc(iwc):
    """A volume file's `iwc` (g m^-3, 0 = clear sky) -> log10 IWC, clear sky at -inf."""
    iwc = iwc.astype(np.float32)
    return np.where(iwc > 0, np.log10(np.maximum(iwc, 1e-30)), -np.inf)


def render(geo, tif, msg_n, era5_cache, opts, volumes=None, sim=None):
    """One scene -> {obs, sim, ren_<name>, iwp_<name>, ...}.

    geo: `geometry.Geos`; tif: its 16 bands [16, H, W]; msg_n: MSG number; era5_cache: the crop file.
    volumes: {name: log10 IWC [L, H, W] (g m^-3, level 0 on top, -inf = clear)}.
    sim: the clear-sky BT from an earlier render (it depends on ERA5 only).
    """
    H, W = tif.shape[1:]
    i, j = np.meshgrid(np.arange(H) + 0.5, np.arange(W) + 0.5, indexing="ij")
    lon, lat = geo.lonlat(i, j)
    satz, sunz, _ = angle_maps(geo, H, W)
    t = geo.scan_time(H / 2)
    print(f"{Path(era5_cache).stem}: MSG{msg_n} {t:%Y-%m-%d %H:%M} UTC, {lat.mean():.1f}N "
          f"{lon.mean():.1f}E", flush=True)
    era, levels = era5_at_pixels(lat, lon, t, era5_cache)
    flat = dict(satz=satz.ravel(), sunz=sunz.ravel(), lat=lat.ravel(), lon=lon.ravel(), t=t,
                msg_n=msg_n, opts=opts)
    if sim is None:
        sim = rttov_clear(era, levels, **flat).reshape(H, W)
    s = dict(obs=tif[CHANNELS.index("WV_062")], ir108=tif[CHANNELS.index("IR_108")], sim=sim,
             refl=tif[RGB_REFL], satz=satz, sunz=sunz, lat=lat, lon=lon, time=str(t), msg=msg_n)
    lo, hi = bounds("iwc")
    coords = ptq = None                       # volume-independent: built once, for the first
    for name, log10 in (volumes or {}).items():
        t0 = time.time()
        L = log10.shape[0]
        if coords is None:
            coords, ptq = slant_coords(geo, L, H, W), cloudy_levels(era, levels, L)
        # slanted in [0, 1] display space (clear sky 0), as the volume fades in log IWC
        vol = np.clip((log10 - lo) / (hi - lo), 0, 1).astype(np.float32)
        slant = slant_columns(geo, vol, H, W, coords)
        iwc = np.where(slant > 0, 10.0 ** (lo + (hi - lo) * slant), 0.0)        # g m^-3
        s[f"iwp_{name}"] = iwc.sum(0) * LEVEL_M                               # g m^-2 along the ray
        s[f"ren_{name}"] = rttov_cloudy(era, levels, iwc.reshape(L, -1).T, **flat, ptq=ptq).reshape(H, W)
        print(f"  {name} rendered in {time.time() - t0:.0f} s", flush=True)
    return s
