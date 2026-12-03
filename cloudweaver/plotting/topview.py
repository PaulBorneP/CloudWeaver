"""Top views of a volume [L, H, W] in display space (NaN where unobserved): the water path, cloud
heights, and the running mean a curtain sweep paints into.

Two IWP display scales: `IWP_LOG_RANGE` (log10 IWP) and `IWP_LOG1P_RANGE` (log10(1 + IWP)).
"""
import numpy as np
import torch

from cloudweaver.plotting.style import (CLEAR_COLOR, CMAP, HEIGHT_CMAP, HEIGHT_RANGE_KM, LEVEL_M,
                                bounds, is_log, level_altitudes_km, to_display)

__all__ = ["CLEAR_COLOR", "HEIGHT_CMAP", "HEIGHT_RANGE_KM", "IWP_CMAP", "IWP_LOG_RANGE",
           "IWP_LOG1P_RANGE", "CLOUD_MARGIN_DEC", "DZ_M", "CurtainAccumulator", "cloud_heights",
           "draw_iwp_map", "log_field", "water_path"]

DZ_M = LEVEL_M
IWP_CMAP = CMAP
# fixed log10 IWP (g m^-2) range, so colours compare across scenes
IWP_LOG_RANGE = (-3.0, 4.0)
# log10(1 + IWP [g m^-2])
IWP_LOG1P_RANGE = (0.0, 3.0)

# cloudy above the clear-sky floor + this many decades (measured cloud stays above -4.81)
CLOUD_MARGIN_DEC = 0.15


def water_path(vol_disp, name, dz_m=DZ_M):
    """Display-space volume [L, H, W] -> water path [H, W] (g m^-2 for IWC): the cloudy excess over
    the clear-sky floor; clear columns 0, unobserved NaN.
    """
    disp_lo, _ = bounds(name)
    log = is_log(name)
    phys = 10 ** vol_disp if log else vol_disp
    floor = 10 ** disp_lo if log else disp_lo
    excess = np.clip(phys - floor, 0.0, None)                  # g m^-3
    with np.errstate(invalid="ignore"):
        allnan = np.isnan(vol_disp).all(axis=0)
        return np.where(allnan, np.nan, np.nansum(excess, axis=0) * dz_m)


def log_field(a, vmin):
    """log10 of a water path, clear columns at the floor (NaN, unobserved, left undrawn)."""
    a = np.asarray(a, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isnan(a), np.nan, np.log10(np.clip(a, 10 ** vmin, None)))


def draw_iwp_map(ax, iwp, vrange=IWP_LOG_RANGE, bad="0.3", title=None):
    """A water-path map [H, W] on `ax`, log10 on `vrange` -> the image."""
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap(IWP_CMAP).copy()
    cmap.set_bad(bad)
    im = ax.imshow(log_field(iwp, vrange[0]), cmap=cmap, vmin=vrange[0], vmax=vrange[1],
                   interpolation="none")
    ax.set_xticks([]); ax.set_yticks([])
    if title is not None:
        ax.set_title(title, fontsize=9)
    return im


def cloud_heights(vol_disp, name):
    """Display-space volume [L, H, W] -> (top, base) [H, W] in km, cloudy above the floor +
    `CLOUD_MARGIN_DEC`; NaN for a clear or unobserved column.
    """
    L = vol_disp.shape[0]
    alt = level_altitudes_km(L)                          # index 0 is the top level
    cloudy = np.nan_to_num(vol_disp, nan=-np.inf) > bounds(name)[0] + CLOUD_MARGIN_DEC
    anyc = cloudy.any(axis=0)
    top = alt[cloudy.argmax(axis=0)]
    base = alt[L - 1 - cloudy[::-1].argmax(axis=0)]
    return tuple(np.where(anyc, h, np.nan).astype(np.float32) for h in (top, base))


class CurtainAccumulator:
    """Running mean of curtain curtains on a [L, H, W] volume: `add(ys, xs, curtain [L, n])` (float64)."""

    def __init__(self, L, H, W, device="cpu", dtype=torch.float64):
        self.acc = torch.zeros(L, H, W, device=device, dtype=dtype)
        self.hits = torch.zeros(H, W, device=device, dtype=dtype)

    def add(self, ys, xs, curtain):
        ys = torch.as_tensor(np.asarray(ys), dtype=torch.long, device=self.acc.device)
        xs = torch.as_tensor(np.asarray(xs), dtype=torch.long, device=self.acc.device)
        c = torch.as_tensor(np.asarray(curtain) if not torch.is_tensor(curtain) else curtain)
        c = c.to(device=self.acc.device, dtype=self.acc.dtype)
        # pixel-major view of the accumulator: one scatter for every level at once
        self.acc.permute(1, 2, 0).index_put_((ys, xs), c.T, accumulate=True)
        self.hits.index_put_((ys, xs), torch.ones_like(ys, dtype=self.hits.dtype),
                             accumulate=True)

    @property
    def observed(self):
        """[H, W] bool: pixels at least one curtain crossed."""
        return self.hits > 0

    def volume(self):
        """The mean volume [L, H, W] as numpy float32, NaN where no curtain passed."""
        vol = torch.where(self.observed, self.acc / self.hits.clamp(min=1),
                          torch.full_like(self.acc, float("nan")))
        return vol.float().cpu().numpy()


def target_water_path(model, batch, idx, ch, name, w, dz_m=DZ_M):
    """The measured curtain's water path on its overpass pixels -> [H, W], NaN off the track."""
    mask = batch["overpass_mask"][idx].cpu().numpy() > 0
    out = np.full(mask.shape, np.nan)
    gt = model.target_channels(batch)[idx, ch].float().cpu().numpy()   # [L, N]
    ys, xs = np.nonzero(mask)                                          # row-major order
    n = min(len(xs), w, gt.shape[-1])
    if n == 0:
        return out
    out[ys[:n], xs[:n]] = water_path(to_display(gt[:, :n], name), name, dz_m)
    return out
