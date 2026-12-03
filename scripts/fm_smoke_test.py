"""Smoke test of the training stack on CPU: one real FDL batch through `configs/train.yaml`'s
datamodule and model, the shapes each network sees, one training loss and its backward.
Checks the wiring (data, config, model), not convergence.

    python scripts/fm_smoke_test.py [hydra overrides ...]
"""
import argparse

import hydra
import torch

from cloudweaver.evaluate.common import load_cfg


def main(overrides=()):
    cfg = load_cfg(["data.loaders.train.num_workers=0",
                    "~data.loaders.train.prefetch_factor",
                    "~data.loaders.train.persistent_workers",
                    "data.loaders.train.batch_size=2", *overrides])
    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup()
    batch = next(iter(datamodule.train_dataloader()))
    print("batch:")
    for k, v in batch.items():
        print(f"  {k:14s}: " + (f"{tuple(v.shape)} {v.dtype}" if torch.is_tensor(v)
                                 else f"{type(v).__name__} {v[:3] if isinstance(v, list) else v}"))

    model = hydra.utils.instantiate(cfg.model.instance).train()
    for name in ("denoiser", "conditioner"):
        net = getattr(model, name)
        print(f"{name:12s}: {type(net).__name__}, {sum(p.numel() for p in net.parameters()):,} params")

    cond, cond_mask = model.encode_cond(batch)
    print(f"conditioner input  : {tuple(model.cond_input(batch).shape)}")
    print(f"conditioner tokens : {tuple(cond.shape)}, real per sample {cond_mask.sum(1).tolist()}")
    print(f"generated curtain  : ({model.out_channels}, {model.img_size[0]}, {model.img_size[1]})")
    loss = model.fm_loss(batch)
    loss.backward()
    n_grad = sum(p.grad is not None for p in model.parameters())
    print(f"training loss      : {loss.item():.4f}, gradients on {n_grad} / "
          f"{sum(1 for _ in model.parameters())} tensors")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. model.instance.inpainting_prob=0")
    main(p.parse_args().overrides)
