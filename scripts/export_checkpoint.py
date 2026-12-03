"""A training checkpoint -> the release checkpoint: the EMA weights of the two networks only,
the denoiser under `CurtainUNet` names.

    python scripts/export_checkpoint.py <run>/checkpoints/periodic_epoch039.ckpt checkpoints/cloudweaver_fdl.pt

The output is `{"state_dict", "epoch", "global_step", "source"}`; `cloudweaver.evaluate.common.
load_model` builds the model from `configs/` and loads it strictly. Checkpoints whose denoiser
was the patched diffusers U-Net (every run trained before CurtainUNet existed, the released one
included) are mapped by `curtain_unet.from_diffusers_state_dict`; the two compute the same
function bit for bit (tests/test_curtain_unet.py).
"""
import argparse
from pathlib import Path

import torch

from cloudweaver.model.flow_matching_module import checkpoint_weights
from cloudweaver.model.network.curtain_unet import from_diffusers_state_dict

NETS = ("denoiser.", "conditioner.")


def export(src, dst, weights="ema"):
    state = torch.load(src, map_location="cpu", weights_only=False)
    sd, used = checkpoint_weights(state, weights)
    if used != weights:
        raise ValueError(f"{src}: no {weights} weights in the checkpoint")
    den = {k[len("denoiser."):]: v for k, v in sd.items() if k.startswith("denoiser.")}
    # diffusers names: `down_blocks.*`; CurtainUNet's: `down.*`
    if any(k.startswith("down_blocks.") for k in den):
        den = from_diffusers_state_dict(den)
    out = {f"denoiser.{k}": v for k, v in den.items()}
    out.update({k: v for k, v in sd.items() if k.startswith("conditioner.")})
    dropped = sorted(k for k in sd if not k.startswith(NETS))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": out, "epoch": state.get("epoch"),
                "global_step": state.get("global_step"), "source": Path(src).name}, dst)
    print(f"{dst}: {len(out)} tensors ({weights}), epoch {state.get('epoch')}, "
          f"dropped {len(dropped)} non-network entries {dropped[:4]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--weights", choices=["ema", "raw"], default="ema")
    a = p.parse_args()
    export(a.src, a.dst, a.weights)
