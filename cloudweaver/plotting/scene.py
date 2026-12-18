"""The conditioning scene: one band with the overpass (`draw_cond`), natural-colour RGB by day /
10.8 um IR by night (`draw_scene`) and the 6.2 um band. Inputs are one sample's
normalized bands; bands are named by wavelength (`band_index`).
"""
import matplotlib.colors as mcolors
import numpy as np

# The overpass mask drawn over a scene: transparent off the track, red on it.
OVERPASS_CMAP = mcolors.LinearSegmentedColormap.from_list("", [(0, 0, 0, 0), (1, 0, 0, 1)])

IR_BAND = 6                # 10.8um BT (not 8: that is 13.4um CO2)
IR120_BAND = 7             # 12.0um BT, the split-window partner of IR_BAND
WV_BAND = 9                # 6.2um water vapour BT (not 4: that is 8.7um)
REFL_BANDS = (0, 1, 2)     # 0.6 / 0.8 / 1.6um reflectance, [0,100] -> [-1,1] (~0 at night)
SZA_BAND = 13              # solar zenith, radians (ch 11 is the satellite zenith: ~50-56 deg and
                           # constant, while ch 13 passes 90 deg at night)
BT_NORM_K = (180.0, 350.0)  # NormalizeImage's bt_min / bt_max: [-1, 1] <-> K
NR_NORM = (0.0, 100.0)      # NormalizeImage's nr_min / nr_max: [-1, 1] <-> reflectance (%)

# SEVIRI band by wavelength -> model channel (checked by value against the raw GeoTIFFs)
MSG_CHANNELS = {"0.6": 0, "0.8": 1, "1.6": 2, "3.9": 3, "8.7": 4, "9.7": 5, "10.8": 6,
                "12.0": 7, "13.4": 8, "6.2": 9, "7.3": 10}


def band_index(band):
    """The model channel of SEVIRI band `band` ("10.8", ...)."""
    if band not in MSG_CHANNELS:
        raise ValueError(f"band {band!r}: expected one of {list(MSG_CHANNELS)}")
    return MSG_CHANNELS[band]

# Natural-colour RGB: divided by cos(SZA), stretched so the p99.5 is white, gamma 0.7.
# Ice absorbs at 1.6 um: ice cloud is cyan, water cloud white.
RGB_ORDER = (2, 1, 0)      # natural colour: R=1.6um, G=0.8um, B=0.6um
RGB_GAMMA = 0.7            # gamma on the stretched [0,1] reflectance (0.5 read too bright)
RGB_WHITE_PCT = 99.5       # this percentile of the scene maps to white ...
RGB_WHITE_MIN = 0.3        # ... but never below this, so a cloud-free scene is not blown out
COS_SZA_MIN = 0.1          # cap the illumination correction near the terminator (SZA ~84 deg)
DAY_THRESH = 0.05          # mean raw [0,1] reflectance above this => day

# 6.2 um: inverted grey (cold = white) on a fixed range (test scenes' 1st-99th pct)
WV_RANGE_K = (210.0, 250.0)


def _np(a):
    return a.float().cpu().numpy() if hasattr(a, "cpu") else np.asarray(a, dtype=np.float32)


def scene_bands(image):
    """[C, H, W] normalized image -> (ir, refl [3,H,W], sza, wv, ir120) numpy float32."""
    return (_np(image[IR_BAND]), _np(image[list(REFL_BANDS)]), _np(image[SZA_BAND]),
            _np(image[WV_BAND]), _np(image[IR120_BAND]))


def to_kelvin(band):
    lo, hi = BT_NORM_K
    return lo + (_np(band) + 1) / 2 * (hi - lo)


def scene_rgb(ir, refl, sza):
    """RGB if the reflectances carry signal, else the 10.8 um band -> ([H, W, 3] in [0, 1], label).
    `refl` [3, H, W] and `sza` [H, W] (radians) may be None (IR only).
    """
    if refl is not None and sza is not None:
        r01 = (_np(refl) + 1) / 2                                  # back to raw/100
        if float(r01.mean()) > DAY_THRESH:
            r = r01 / np.clip(np.cos(_np(sza)), COS_SZA_MIN, None)
            r = r / max(float(np.percentile(r, RGB_WHITE_PCT)), RGB_WHITE_MIN)
            rgb = np.stack([r[c] for c in RGB_ORDER], axis=-1)
            return np.clip(rgb, 0, 1) ** RGB_GAMMA, "RGB (day)"
    import matplotlib.pyplot as plt
    ir = _np(ir)
    g = (ir - ir.min()) / max(float(ir.max() - ir.min()), 1e-12)
    # without reflectance bands, IR says nothing about day or night
    return (plt.get_cmap("Blues_r")(g)[..., :3],
            "10.8um IR" + (" (night)" if refl is not None else ""))


def draw_scene(ax, ir, refl, sza):
    """`scene_rgb` drawn on `ax` -> its short panel label."""
    rgb, label = scene_rgb(ir, refl, sza)
    ax.imshow(rgb, interpolation="none")
    return label


def draw_wv(ax, wv):
    """6.2um band (normalized [H, W]) in K, inverted grey -> the image, for a colorbar."""
    return ax.imshow(to_kelvin(wv), cmap="gray_r", vmin=WV_RANGE_K[0], vmax=WV_RANGE_K[1],
                     interpolation="none")


def draw_scene_cond(ax, image, mask=None):
    """The scene (`scene_rgb`) with the overpass mask in red -> its label."""
    ir, refl, sza = scene_bands(image)[:3]
    label = draw_scene(ax, ir, refl, sza)
    if mask is not None:
        ax.imshow((_np(mask) > 0).astype(float), cmap=OVERPASS_CMAP, vmin=0, vmax=1,
                  interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    return label


def draw_cond(ax, image, mask=None, band="10.8", cmap="Blues"):
    """One band of the image [C, H, W] with the overpass mask in red -> the band's title."""
    ax.imshow(_np(image[band_index(band)]), cmap=cmap, interpolation="none")
    if mask is not None:
        ax.imshow((_np(mask) > 0).astype(float), cmap=OVERPASS_CMAP, vmin=0, vmax=1,
                  interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    return f"{band}um"
