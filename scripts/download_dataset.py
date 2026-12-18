"""Download the FDL 3D-clouds dataset (Cloud3DTACO) from source.coop, no account needed: the MSG
finetune split into DATA/FDL/finetune/msg by default (or set FDL_DIR).

    python scripts/download_dataset.py [--out-dir DATA/FDL] [--workers 32] [--fraction 0.05 --seed 0]

`--fraction` downloads a seeded fraction of each split and writes its own index,
METADATA/collection_frac<f>_seed<s>.parquet: use it (training and every `cloudweaver` command)
with `export FDL_PARQUET=METADATA/collection_frac<f>_seed<s>.parquet`.
Re-running only fetches what is missing.
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from tqdm import tqdm

ENDPOINT = "https://data.source.coop"
BUCKET = "taco"
DATASET_ROOT = "3dclouds"


def make_client(workers: int):
    return boto3.client(
        "s3",
        endpoint_url=ENDPOINT,
        config=Config(
            signature_version=UNSIGNED,
            max_pool_connections=max(workers, 64),
            connect_timeout=30,
            read_timeout=300,
            retries={"max_attempts": 5, "mode": "adaptive"},
        ),
    )


def list_keys(s3, prefix: str, retries: int = 5) -> list[str]:
    keys: list[str] = []
    token = None
    while True:
        kw = {"Bucket": BUCKET, "Prefix": prefix}
        if token:
            kw["ContinuationToken"] = token
        for attempt in range(retries):
            try:
                resp = s3.list_objects_v2(**kw)
                break
            except (ClientError, BotoCoreError) as exc:
                if attempt == retries - 1:
                    raise
                sys.stderr.write(f"list_objects_v2 retry {attempt + 1}: {exc}\n")
                time.sleep(2**attempt)
        for obj in resp.get("Contents", []):
            keys.append(obj["Key"])
        if not resp.get("IsTruncated"):
            break
        token = resp.get("NextContinuationToken")
    return keys


def download_one(s3, key: str, dest: Path, retries: int) -> tuple[str, bool]:
    if dest.exists() and dest.stat().st_size > 0:
        return key, True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for attempt in range(retries):
        try:
            s3.download_file(BUCKET, key, str(tmp))
            tmp.rename(dest)
            return key, True
        except (ClientError, BotoCoreError, OSError) as exc:
            if attempt == retries - 1:
                sys.stderr.write(f"FAILED {key}: {exc}\n")
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                return key, False
            time.sleep(2**attempt)
    return key, False


def fetch_metadata(s3, mode: str, sat: str, out_dir: Path, retries: int) -> list[Path]:
    prefix = f"{DATASET_ROOT}/{mode}/{sat}/METADATA/"
    keys = [k for k in list_keys(s3, prefix) if k.endswith(".parquet")]
    if not keys:
        raise RuntimeError(f"No METADATA/*.parquet found under s3://{BUCKET}/{prefix}")
    local_paths: list[Path] = []
    root = f"{DATASET_ROOT}/"  # strip "3dclouds/", keep "<mode>/<sat>/METADATA/<file>"
    for key in keys:
        rel = key[len(root) :]
        dest = out_dir / rel
        _, ok = download_one(s3, key, dest, retries)
        if not ok:
            raise RuntimeError(f"Failed to download metadata {key}")
        local_paths.append(dest)
    return local_paths


def subset_collection(parquets: list[Path], fraction: float, seed: int) -> set[int]:
    """Sample `fraction` of collection.parquet per split, write the kept rows beside it,
    return their internal:current_id values (= the sample's DATA/<id>/ directory)."""
    (coll,) = [p for p in parquets if p.name == "collection.parquet"]
    df = pd.read_parquet(coll)
    kept = (df.groupby("split", group_keys=False)
              .sample(frac=fraction, random_state=seed)
              .sort_index())          # keep the parquet's own (tile-sorted) row order
    out = coll.with_name(f"collection_frac{fraction:g}_seed{seed}.parquet")
    kept.to_parquet(out)
    counts = kept["split"].value_counts().to_dict()
    print(f"Subset {fraction:g} (seed {seed}): {len(kept):,}/{len(df):,} samples {counts} -> {out}\n"
          f"Use it with: export FDL_PARQUET=METADATA/{out.name}")
    return set(kept["internal:current_id"].astype(int))


def build_tasks(
    mode: str, sat: str, parquets: list[Path], out_dir: Path, keep_ids: set[int] | None = None
) -> list[tuple[str, Path]]:
    tasks: list[tuple[str, Path]] = []
    prefix = f"{DATASET_ROOT}/{mode}/{sat}/DATA"
    local_root = out_dir / mode / sat / "DATA"
    # finetune: per-file rows via internal:relative_path; pretraining: collection.parquet only,
    # files named "<current_id>.tif"
    if mode == "pretraining":
        parquets = [p for p in parquets if p.name == "collection.parquet"]
    else:
        parquets = [p for p in parquets if p.name != "collection.parquet"]
    for pq in parquets:
        print(f"Reading {pq} …")
        df = pd.read_parquet(pq)
        if "internal:source_file" in df.columns and df["internal:source_file"].notna().any():
            raise RuntimeError(
                f"{pq.name} references ZIP containers via internal:source_file; "
                "ZIP mode not supported by this downloader."
            )
        if "internal:relative_path" in df.columns:
            for rel in df["internal:relative_path"].dropna().astype(str):
                rel = rel.lstrip("/")
                # finetune paths are "<current_id>/<file>.tif"
                if keep_ids is not None and int(rel.split("/", 1)[0]) not in keep_ids:
                    continue
                tasks.append((f"{prefix}/{rel}", local_root / rel))
        elif "internal:current_id" in df.columns:
            for cid in df["internal:current_id"].dropna():
                rel = f"{int(cid)}.tif"
                tasks.append((f"{prefix}/{rel}", local_root / rel))
    return tasks


def main(mode: str, out_dir: Path, workers: int, retries: int, sats: list[str],
         fraction: float | None = None, seed: int = 0) -> None:
    if fraction is not None and mode != "finetune":
        raise ValueError("--fraction is only implemented for --mode finetune")
    s3 = make_client(workers)

    all_tasks: list[tuple[str, Path]] = []
    for sat in sats:
        print(f"[{mode}/{sat}] fetching metadata …")
        parquets = fetch_metadata(s3, mode, sat, out_dir, retries)
        keep_ids = subset_collection(parquets, fraction, seed) if fraction is not None else None
        tasks = build_tasks(mode, sat, parquets, out_dir, keep_ids)
        print(f"[{sat}] {len(tasks):,} files from {len(parquets)} parquet(s)")
        all_tasks.extend(tasks)

    already = sum(1 for _, p in all_tasks if p.exists() and p.stat().st_size > 0)
    if already:
        print(f"Skipping {already:,} already-downloaded files.")
    print(f"Total: {len(all_tasks):,} files")

    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(download_one, s3, key, dest, retries) for key, dest in all_tasks]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Downloading"):
            key, ok = fut.result()
            if not ok:
                failed.append(key)

    print(f"\nDone. {len(all_tasks) - len(failed):,} OK, {len(failed):,} failed.")
    if failed:
        log = out_dir / "failed_urls.txt"
        log.write_text("\n".join(failed))
        print(f"Failed keys written to {log}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=["finetune", "pretraining"], default="finetune")
    parser.add_argument("--out-dir", type=Path, default=Path("DATA/FDL"),
                        help="the split lands in <out-dir>/<mode>/<sat>")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument(
        "--sats",
        type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
        default=["msg"],
    )
    parser.add_argument("--fraction", type=float, default=None,
                        help="finetune only: download a seeded random fraction per split")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args.mode, args.out_dir, args.workers, args.retries, args.sats,
         args.fraction, args.seed)
