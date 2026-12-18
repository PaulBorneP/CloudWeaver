"""Upload the release checkpoint to the Hugging Face hub repo `common.HF_REPO` (`huggingface-cli login` first).

    python scripts/upload_checkpoint.py [--private]
"""
import argparse

from huggingface_hub import HfApi

from cloudweaver.evaluate.common import CHECKPOINT, HF_REPO

CARD = f"""---
license: mit
tags: [clouds, satellite, flow-matching, cloudsat]
---
# CloudWeaver (FDL)

Flow-matching model that generates CloudSat-like ice water content curtains, and 3D volumes from
them, under a SEVIRI image. Trained on the FDL 3D-clouds dataset (MSG).
Code and usage: the CloudWeaver repository. `{CHECKPOINT.name}` holds the EMA weights of the
conditioner and the denoiser; `cloudweaver.evaluate.common.load_model` downloads and loads it.
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--private", action="store_true")
    a = p.parse_args()
    api = HfApi()
    api.create_repo(HF_REPO, repo_type="model", private=a.private, exist_ok=True)
    api.upload_file(path_or_fileobj=str(CHECKPOINT), path_in_repo=CHECKPOINT.name, repo_id=HF_REPO)
    api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=HF_REPO)
    print(f"https://huggingface.co/{HF_REPO}")


if __name__ == "__main__":
    main()
