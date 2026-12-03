

"""The per-sample transforms, applied in `TransformsWrapper` order (configs/data/fdl.yaml):
NormalizeImage -> AddTimeChannels (15 -> 17 channels) -> FillNaN -> NormalizeCloudSat."""
from typing import Any

import numpy as np
from omegaconf import DictConfig

from cloudweaver.data.constants import BAND_TYPES, CS_VARS


class NormalizeImage:
    """MinMax normalize reflectance/BT bands, convert angles to radians."""
    def __init__(self, nr_min=0, nr_max=100, bt_min=180, bt_max=350):
        self.nr_min, self.nr_max = nr_min, nr_max
        self.bt_min, self.bt_max = bt_min, bt_max

    def __call__(self, d):
        img = d["image"]
        for i, bt in enumerate(BAND_TYPES):
            if bt == "nr":
                img[i] = 2 * (np.clip(img[i], self.nr_min, self.nr_max) - self.nr_min) / (self.nr_max - self.nr_min) - 1
            elif bt == "bt":
                img[i] = 2 * (np.clip(img[i], self.bt_min, self.bt_max) - self.bt_min) / (self.bt_max - self.bt_min) - 1
            elif bt == "angle_azi":
                img[i] = np.pi * img[i] / 180.0          # [0°,360°] → [0, 2π]
            elif bt == "angle_zen":
                img[i] = np.pi * img[i] / 180.0          # [0°, 180°] → [0, π]
        d["image"] = img
        return d


class AddTimeChannels:
    """Append fractional year and fractional day, tiled to (H, W). `date` is the parquet's
    `stac:time_start` (1-2 h early, `full_disk.fdl_date`).
    """
    def __init__(self, h=256, w=256):
        self.h, self.w = h, w

    def __call__(self, d):
        from datetime import datetime
        dt = datetime.fromisoformat(d["date"])
        frac_year = np.clip(int(dt.strftime("%j")) / 365, 0, 1)
        frac_day = np.clip(dt.hour / 24 + dt.minute / 1440 + dt.second / 86400, 0, 1)
        time_2d = np.full((2, self.h, self.w), 0, dtype=np.float32)
        time_2d[0] = frac_year
        time_2d[1] = frac_day
        d["image"] = np.concatenate([d["image"], time_2d], axis=0)
        return d


class FillNaN:
    """Replace NaN in image with 0."""
    def __call__(self, d):
        d["image"] = np.nan_to_num(d["image"], nan=0.0)
        return d


class NormalizeCloudSat:
    """Each curtain channel to [-1, 1]: log10 clipped to [lo, hi] (`CS_VARS`), min-maxed. Clear sky
    and the padding past `raw_W` land at -1; levels `top` / `bottom` are cropped (125 -> 80).
    """
    def __init__(self, top=25, bottom=20):
        self.top, self.bottom = top, bottom

    def __call__(self, d):
        cs = d["target"]  # (C, along_track, height), NaN only in padding rows
        raw_W = d["raw_W"]
        for i, name in enumerate(d["channel_names"]):
            _, lo, hi = CS_VARS[name]["norm"]
            log_lo, log_hi = np.log10(lo), np.log10(hi)
            real = np.log10(np.clip(cs[i, :raw_W], lo, hi))
            cs[i, :raw_W] = 2 * (real - log_lo) / (log_hi - log_lo) - 1
        cs[:, raw_W:, :] = -1.0
        d["target"] = cs[..., self.top:cs.shape[-1] - self.bottom]
        return d

    @staticmethod
    def inverse_transform(x, channel_names, channel_dim=1):
        """[-1, 1] -> physical units, per channel (torch)."""
        out = x.clone()
        for i, name in enumerate(channel_names):
            _, lo, hi = CS_VARS[name]["norm"]
            log_lo, log_hi = float(np.log10(lo)), float(np.log10(hi))
            sl = [slice(None)] * x.ndim
            sl[channel_dim] = i
            sl = tuple(sl)
            out[sl] = 10 ** ((out[sl] + 1) / 2 * (log_hi - log_lo) + log_lo)
        return out


class TransformsWrapper:
    def __init__(self, transforms_cfg: DictConfig) -> None:
        transforms = []
        if not transforms_cfg.get("order"):
            raise RuntimeError(
                "TransformsWrapper requires param <order>, i.e."
                "order of transforms as List[transform name]"
            )
        for transform_name in transforms_cfg.get("order"):
            transform = transforms_cfg.get(transform_name)
            transforms.append(transform)
            self.transforms = transforms

    def __call__(self, data: Any, **kwargs: Any) -> Any:
        """Apply the transforms in `order`."""

        for transform in self.transforms:
            data = transform(d=data, **kwargs)
        return data
