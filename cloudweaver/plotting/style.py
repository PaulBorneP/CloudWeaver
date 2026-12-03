"""How a curtain variable is shown (label, unit, colour scale) and converted between its spaces:
"norm" (NormalizeCloudSat's [-1, 1], the model's), "stored" ((norm + 1) / 2, the caches'),
"display" (physical, or log10 for a log variable) and "physical" (g m-3). Numpy or torch.
Also the curtain geometry (`LEVEL_M`, `level_altitudes_km`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from cloudweaver.data.constants import CS_VARS

CMAP = "turbo"
SPACES = ("norm", "stored", "display", "physical")

# Vertical geometry: 240 m CloudSat bins; NormalizeCloudSat(top=25, bottom=20) keeps the 80
# levels from 0 km (bottom) to 18.96 km (top).
LEVEL_M = 240.0
BOTTOM_KM = 0.0

HEIGHT_CMAP = "viridis"        # cloud-top / base heights [km]
HEIGHT_RANGE_KM = (0.0, 19.2)  # the curtain's own level range, shared by top & base
CLEAR_COLOR = "0.85"           # light grey: a column with no cloud


@dataclass(frozen=True)
class Style:
    name: str
    label: str
    unit: str
    is_log: bool
    vmin: float                # colour scale, display space
    vmax: float
    cmap: str = CMAP

    @property
    def bounds(self):
        return self.vmin, self.vmax

    # --- conversions -------------------------------------------------------------------
    def to_display(self, x, space="norm"):
        """`x` in `space` -> display space."""
        if space == "display":
            return x
        if space == "physical":
            return _log10(x) if self.is_log else x
        mode, lo, hi = CS_VARS[self.name]["norm"]
        a, b = (np.log10(lo), np.log10(hi)) if mode == "log" else (lo, hi)
        u = (x + 1.0) * 0.5 if space == "norm" else _check(space, x)
        return u * (b - a) + a

    def from_display(self, d, space="norm"):
        """Display space -> `space`, the inverse of `to_display` (exact: both maps are affine)."""
        if space == "display":
            return d
        if space == "physical":
            return 10.0 ** d if self.is_log else d
        mode, lo, hi = CS_VARS[self.name]["norm"]
        a, b = (np.log10(lo), np.log10(hi)) if mode == "log" else (lo, hi)
        u = (d - a) / (b - a)
        return u * 2.0 - 1.0 if space == "norm" else _check(space, u)

    def to_physical(self, x, space="norm"):
        """`x` in `space` -> physical units."""
        d = self.to_display(x, space)
        return 10.0 ** d if self.is_log else d


def _check(space, x):
    if space != "stored":
        raise ValueError(f"space {space!r}: expected one of {SPACES}")
    return x


def _log10(x):
    return x.log10() if hasattr(x, "log10") else np.log10(x)


@lru_cache(maxsize=None)
def style(name):
    """The `Style` of curtain variable `name` (`CS_VARS`)."""
    v = CS_VARS[name]
    mode, lo, hi = v["norm"]
    vmin, vmax = (np.log10(lo), np.log10(hi)) if mode == "log" else (lo, hi)
    return Style(name, v["display_name"], v["unit"], mode == "log", float(vmin), float(vmax))


# --- name-keyed shortcuts ---------------------------------------------------------------
def label(name):
    return style(name).label


def unit(name):
    return style(name).unit


def is_log(name):
    return style(name).is_log


def bounds(name):
    """Display vmin / vmax of variable `name`."""
    return style(name).bounds


def to_display(x, name, space="norm"):
    return style(name).to_display(x, space)


def from_display(d, name, space="norm"):
    return style(name).from_display(d, space)


def to_physical(x, name, space="norm"):
    return style(name).to_physical(x, space)


def level_altitudes_km(n_levels, bottom_km=BOTTOM_KM):
    """Altitude (km) of each curtain level, index 0 at the top, the last at `bottom_km`."""
    return (n_levels - 1 - np.arange(n_levels)) * (LEVEL_M / 1000.0) + bottom_km
