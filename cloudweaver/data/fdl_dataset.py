"""The FDL dataset (MSG/SEVIRI image + CloudSat curtain pairs), as released on source.coop
(`scripts/download_dataset.py`) or packed into tar shards (`scripts/build_fdl_shards.py`).

`root` is the MSG folder: `METADATA/collection.parquet` indexes the samples, and each sample
is two GeoTIFFs, either loose (`DATA/<id>/{geo_patch,cloudsat_aligned}.tif`) or inside a tar
shard (`SHARDS/<file>`, at the byte offsets the sharded parquet's `shard:*` columns give).
"""
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from torch.utils.data import Dataset

from cloudweaver.data.constants import BAND_MAPPING, CS_VARS

log = logging.getLogger(__name__)

PARQUET = "METADATA/collection.parquet"
SPLITS = ("train", "validation", "test")


def _read(args):
    src, bands = args
    if isinstance(src, tuple):  # (shard path, byte offset, size) of a GeoTIFF inside a tar
        path, offset, size = src
        with open(path, "rb") as f:
            f.seek(offset)
            buf = f.read(size)
        with rasterio.MemoryFile(buf) as mem, mem.open() as ds:
            return ds.read(bands)
    with rasterio.open(src) as ds:
        return ds.read(bands)


class FDLDataset(Dataset):
    """One sample per parquet row of `split`:

        image          [15, 256, 256] float32: 11 SEVIRI channels (`BAND_MAPPING`'s order:
                       VIS0.6, VIS0.8, NIR1.6, IR3.9, IR8.7, IR9.7, IR10.8, IR12.0, IR13.4,
                       WV6.2, WV7.3), then satellite / sun zenith and azimuth
        overpass_mask  [256, 256], 1 on the CloudSat track
        target         [C, levels, pad_length] the curtain's `variables`, padded along-track
                       with NaN past `raw_W` (the transforms fill it)
        raw_W          the curtain's true along-track length
        sample_id      the collection-wide `internal:current_id`; seeds every eval draw
        date           the parquet's `stac:time_start` (see `AddTimeChannels`)

    `transforms` (a callable on the sample dict) runs before the curtain is transposed to
    [C, levels, along-track].
    """

    def __init__(self, root, split, pad_length=416, transforms=None, variables=("iwc",),
                 parquet=PARQUET, max_workers=8):
        if split not in SPLITS:
            raise ValueError(f"split {split!r}: expected one of {SPLITS}")
        self.root = Path(root)
        df = pd.read_parquet(self.root / parquet)
        df = df[df["split"] == split].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(f"no rows of {self.root / parquet} in split {split!r}")
        if not (df["cloud3d:satellite"] == "MSG").all():
            raise ValueError("only MSG samples are supported")
        self.df = df
        # parquet written by scripts/build_fdl_shards.py: read GeoTIFFs out of tar shards
        self.sharded = "shard:file" in df.columns
        self.split = split
        # along-track width every curtain is padded to (`cs_pad_length`, 416 >= max raw_W 404)
        self.pad_length = int(pad_length)
        self.transforms = transforms
        self.max_workers = max_workers
        self.variables = list(variables)
        self._img_bands = [b + 1 for b in BAND_MAPPING]
        self._cs_bands = [CS_VARS[n]["band"] + 1 for n in self.variables]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return self.__getitems__([i])[0]

    def __getitems__(self, indices):
        rows = [self.df.iloc[i] for i in indices]
        read_args = []
        for row in rows:
            idx = row["internal:current_id"]
            if self.sharded:
                shard = str(self.root / "SHARDS" / row["shard:file"])
                geo = (shard, int(row["shard:geo_offset"]), int(row["shard:geo_size"]))
                cs = (shard, int(row["shard:cs_offset"]), int(row["shard:cs_size"]))
            else:
                geo = str(self.root / "DATA" / str(idx) / "geo_patch.tif")
                cs = str(self.root / "DATA" / str(idx) / "cloudsat_aligned.tif")
            read_args += [(geo, self._img_bands), (cs, self._cs_bands)]

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            arrays = list(pool.map(_read, read_args))

        samples = []
        for i, row in enumerate(rows):
            img = arrays[2 * i]
            cs = arrays[2 * i + 1].astype(np.float32)
            C, raw_W, W = cs.shape
            for c, name in enumerate(self.variables):
                cs[c] = np.where(np.isnan(cs[c]), CS_VARS[name]["nan_fill"], cs[c])
            if raw_W < self.pad_length:
                padded = np.full((C, self.pad_length, W), np.nan, dtype=cs.dtype)
                padded[:, :raw_W, :] = cs
                cs = padded
            data = {
                "image": img[:-1].astype(np.float32),
                "overpass_mask": img[-1],          # the last mapped band
                "target": cs,
                "channel_names": list(self.variables),
                "raw_W": raw_W,
                "sample_id": int(row["internal:current_id"]),
                "date": str(row["stac:time_start"]),
            }
            if self.transforms is not None:
                data = self.transforms(data)
            # stored [C, along_track, levels]; the model's contract is [C, levels, along_track]
            data["target"] = np.ascontiguousarray(data["target"].transpose(0, 2, 1))
            samples.append(data)
        return samples
