import json
import tarfile

import numpy as np
import pandas as pd
import pytest
import rasterio

from scripts.build_fdl_shards import build
from cloudweaver.data.fdl_dataset import FDLDataset

SUBDIR = "FDL/finetune/msg"
SPLITS = {"train": 7, "validation": 4, "test": 3}


def _tif(path, arr):
    with rasterio.open(path, "w", driver="GTiff", count=arr.shape[0], height=arr.shape[1],
                       width=arr.shape[2], dtype="float32", compress="zstd") as ds:
        ds.write(arr)


@pytest.fixture
def src_root(tmp_path):
    rng = np.random.default_rng(0)
    root, rows, sid = tmp_path / "src", [], 0
    for split, n in SPLITS.items():
        for _ in range(n):
            d = root / SUBDIR / "DATA" / str(sid)
            d.mkdir(parents=True)
            geo = rng.normal(size=(16, 8, 8)).astype(np.float32)
            geo[0, 0, 0] = np.nan
            cs = rng.normal(size=(8, int(rng.integers(3, 10)), 6)).astype(np.float32)
            cs[4, 0, :2] = np.nan
            _tif(d / "geo_patch.tif", geo)
            _tif(d / "cloudsat_aligned.tif", cs)
            rows.append({"internal:current_id": sid, "split": split, "cloud3d:satellite": "MSG",
                         "cloud3d:patch_id": f"p{sid}",
                         "stac:time_start": pd.Timestamp("2015-01-01") + pd.Timedelta(hours=sid)})
            sid += 1
    (root / SUBDIR / "METADATA").mkdir()
    pd.DataFrame(rows).to_parquet(root / SUBDIR / "METADATA" / "collection.parquet")
    (root / SUBDIR / "METADATA" / "finetune_stats.csv").write_text("file,radar_cloud_frac\n")
    return root


def _parquet(root):
    return f"{root}/{SUBDIR}/METADATA/collection.parquet"


def test_sharded_reader_is_bit_identical(src_root, tmp_path):
    dst = tmp_path / "dst"
    build(str(src_root), str(dst), SUBDIR, per_shard=3, workers=2)
    for split in SPLITS:
        a = FDLDataset(src_root / SUBDIR, split, pad_length=12)
        b = FDLDataset(dst / SUBDIR, split, pad_length=12)
        assert not a.sharded and b.sharded
        idx = list(range(len(a)))
        for sa, sb in zip(a.__getitems__(idx), b.__getitems__(idx)):
            for k in ("image", "overpass_mask", "target"):
                np.testing.assert_array_equal(sa[k], sb[k])
            for k in ("raw_W", "sample_id", "date"):
                assert sa[k] == sb[k]
    assert (dst / SUBDIR / "METADATA" / "finetune_stats.csv").exists()


def test_layout_and_order(src_root, tmp_path):
    dst = tmp_path / "dst"
    index = build(str(src_root), str(dst), SUBDIR, per_shard=3, workers=2)
    src = pd.read_parquet(_parquet(src_root))
    pd.testing.assert_frame_equal(index[src.columns], src)       # rows/order untouched
    assert sorted(p.name for p in (dst / SUBDIR / "SHARDS").iterdir()) == [
        "test-00000.tar", "train-00000.tar", "train-00001.tar", "train-00002.tar",
        "validation-00000.tar", "validation-00001.tar"]
    with tarfile.open(dst / SUBDIR / "SHARDS" / "validation-00000.tar") as tf:
        names = tf.getnames()
        meta = json.load(tf.extractfile(names[2]))
    assert names == ["00000007.geo.tif", "00000007.cs.tif", "00000007.json",
                     "00000008.geo.tif", "00000008.cs.tif", "00000008.json",
                     "00000009.geo.tif", "00000009.cs.tif", "00000009.json"]
    assert meta["sample_id"] == 7 and meta["split"] == "validation"
    train_order = [int(n.split(".")[0]) for n in sorted(
        (dst / SUBDIR / "SHARDS").glob("train-*.tar"))
        for n in tarfile.open(n).getnames()[::3]]
    assert sorted(train_order) == list(range(7)) and train_order != list(range(7))


def test_rebuild_skips_finished_shards(src_root, tmp_path):
    dst = tmp_path / "dst"
    build(str(src_root), str(dst), SUBDIR, per_shard=3, workers=2)
    shard = dst / SUBDIR / "SHARDS" / "test-00000.tar"
    mtime = shard.stat().st_mtime_ns
    index = build(str(src_root), str(dst), SUBDIR, per_shard=3, workers=2)
    assert shard.stat().st_mtime_ns == mtime and len(index) == sum(SPLITS.values())
