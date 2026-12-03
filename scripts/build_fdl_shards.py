"""Pack the FDL tree (two GeoTIFFs per sample) into ~1 GB WebDataset tar shards (bytes unchanged).

    <dst-root>/<subdir>/METADATA/collection.parquet   the same rows + shard:* byte offsets
    <dst-root>/<subdir>/SHARDS/{split}-{nnnnn}.tar

`FDLDataset` reads the offsets, so FDL_DIR=<dst-root>/<subdir> is the only change. Resumable.

    python scripts/build_fdl_shards.py --src-root DATA/FDL --dst-root <dir>
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__, indicator=[".git"], pythonpath=True, dotenv=True,
)

import argparse
import io
import json
import os
import shutil
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

KINDS = {"geo.tif": "geo_patch.tif", "cs.tif": "cloudsat_aligned.tif"}
SHARD_COLS = ["shard:file", "shard:geo_offset", "shard:geo_size",
              "shard:cs_offset", "shard:cs_size"]


def plan_shards(df, per_shard, seed):
    """[(shard file name, row positions)] per split; train shuffled, the rest in parquet order."""
    plan = []
    for split in sorted(df["split"].unique()):
        pos = np.flatnonzero(df["split"].to_numpy() == split)
        if split == "train":
            pos = np.random.default_rng(seed).permutation(pos)
        for k, lo in enumerate(range(0, len(pos), per_shard)):
            plan.append((f"{split}-{k:05d}.tar", pos[lo:lo + per_shard]))
    return plan


def _member(tf, name, data):
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode = len(data), 0, 0o444
    tf.addfile(ti, io.BytesIO(data))


def write_shard(path, rows, sample_dir):
    """Write one shard atomically; a finished shard is left alone."""
    if os.path.exists(path):
        return False
    tmp = path + ".tmp"
    with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as tf:
        for _, row in rows.iterrows():
            sid = int(row["internal:current_id"])
            key = f"{sid:08d}"
            for ext, fname in KINDS.items():
                with open(f"{sample_dir}/{sid}/{fname}", "rb") as f:
                    _member(tf, f"{key}.{ext}", f.read())
            meta = {"sample_id": sid, "satellite": row["cloud3d:satellite"],
                    "split": row["split"], "time_start": str(row["stac:time_start"]),
                    "patch_id": row["cloud3d:patch_id"]}
            _member(tf, f"{key}.json", json.dumps(meta).encode())
    os.replace(tmp, path)
    return True


def scan_shard(path, with_json=False):
    """{sample_id: {geo_offset, geo_size, cs_offset, cs_size}} from the tar headers (`with_json`:
    also each sample's `.json`).
    """
    out = {}
    with tarfile.open(path, "r:") as tf:
        for ti in tf:
            key, ext = ti.name.split(".", 1)
            if with_json and ext == "json":
                out.setdefault(int(key), {})["json"] = json.load(tf.extractfile(ti))
            elif ext in KINDS:
                kind = ext.split(".")[0]
                rec = out.setdefault(int(key), {})
                if f"{kind}_offset" in rec:
                    raise ValueError(f"{path}: duplicate member {ti.name}")
                rec[f"{kind}_offset"], rec[f"{kind}_size"] = ti.offset_data, ti.size
    return out


def build_index(df, plan, shard_dir):
    """`df` + shard:* columns, every row located in exactly one shard of its own split."""
    loc = {}
    for name, _ in plan:
        for sid, rec in scan_shard(f"{shard_dir}/{name}").items():
            if sid in loc:
                raise ValueError(f"sample {sid} in both {loc[sid]['file']} and {name}")
            if len(rec) != 4:
                raise ValueError(f"{name}: sample {sid} lacks a member ({sorted(rec)})")
            loc[sid] = {"file": name, **rec}
    ids = df["internal:current_id"].astype(int)
    missing = set(ids) - set(loc)
    if missing:
        raise ValueError(f"{len(missing)} samples not in any shard, e.g. {sorted(missing)[:5]}")
    out = df.copy()
    for col in SHARD_COLS:
        out[col] = [loc[i][col.split(":", 1)[1]] for i in ids]
    wrong = out["shard:file"].str.split("-").str[0] != out["split"]
    if wrong.any():
        raise ValueError(f"{int(wrong.sum())} samples sit in another split's shard")
    return out


def verify(src_root, dst_root, n, seed):
    """Bit-compare `n` random samples per split, directory reader vs shard reader."""
    from cloudweaver.data.fdl_dataset import FDLDataset

    for split in ["train", "validation", "test"]:
        a = FDLDataset(src_root, split, max_workers=16)
        b = FDLDataset(dst_root, split, max_workers=16)
        assert not a.sharded and b.sharded
        idx_b = np.random.default_rng(seed).choice(len(b), min(n, len(b)), replace=False).tolist()
        pos_a = pd.Series(np.arange(len(a)), index=a.df["internal:current_id"])
        idx_a = pos_a[b.df["internal:current_id"].iloc[idx_b]].tolist()
        for sa, sb in zip(a.__getitems__(idx_a), b.__getitems__(idx_b)):
            for k in ("image", "overpass_mask", "target"):
                np.testing.assert_array_equal(sa[k], sb[k], err_msg=f"{split} {sa['sample_id']} {k}")
            for k in ("raw_W", "sample_id", "date"):
                assert sa[k] == sb[k], (split, sa["sample_id"], k)
        print(f"verify {split}: {len(idx_b)} samples identical", flush=True)


def build(src_root, dst_root, subdir, per_shard=512, seed=0, workers=16, limit=None):
    src_meta, dst = f"{src_root}/{subdir}/METADATA", f"{dst_root}/{subdir}"
    shard_dir = f"{dst}/SHARDS"
    os.makedirs(shard_dir, exist_ok=True)
    os.makedirs(f"{dst}/METADATA", exist_ok=True)

    df = pd.read_parquet(f"{src_meta}/collection.parquet")
    if limit is not None:
        df = df.groupby("split", sort=False).head(limit).reset_index(drop=True)
    plan = plan_shards(df, per_shard, seed)
    print(f"{len(df)} samples -> {len(plan)} shards in {shard_dir}", flush=True)

    t0, done = time.time(), 0
    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(write_shard, f"{shard_dir}/{name}", df.iloc[pos],
                            f"{src_root}/{subdir}/DATA") for name, pos in plan]
        for fut in futs:
            done += fut.result()
            if done and done % 10 == 0:
                print(f"  {done} shards written ({time.time() - t0:.0f} s)", flush=True)
    print(f"wrote {done}, skipped {len(plan) - done} existing", flush=True)

    index = build_index(df, plan, shard_dir)
    for f in os.listdir(src_meta):
        if f != "collection.parquet":
            shutil.copy2(f"{src_meta}/{f}", f"{dst}/METADATA/{f}")
    tmp = f"{dst}/METADATA/collection.parquet.tmp"
    index.to_parquet(tmp)
    os.replace(tmp, f"{dst}/METADATA/collection.parquet")
    print(f"index: {len(index)} rows", flush=True)
    return index


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src-root", default=os.environ.get("DATA_DIR"))
    p.add_argument("--dst-root", required=True)
    p.add_argument("--subdir", default="FDL/finetune/msg")
    p.add_argument("--per-shard", type=int, default=512, help="~2 MB/sample -> ~1 GB shards")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=None, help="first N samples per split (trial run)")
    p.add_argument("--verify", type=int, default=200, help="samples per split to bit-compare; 0 = skip")
    args = p.parse_args()

    build(args.src_root, args.dst_root, args.subdir, args.per_shard, args.seed,
          args.workers, args.limit)
    if args.verify:
        verify(f"{args.src_root}/{args.subdir}", f"{args.dst_root}/{args.subdir}",
               args.verify, args.seed)
