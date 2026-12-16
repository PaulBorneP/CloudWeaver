"""What the evaluation scripts share: the model, its data, seeded sampling, and the `.pt` cache.

Ranks (Slurm tasks or RANK / WORLD_SIZE) never communicate: each takes a contiguous shard of the
split, writes its own file (`shard_path`), and `merge_shards` combines them. Every initial noise
is seeded by (seed, sample_id, member) (`member_seeds`), so batching and ranks never change a draw.
Caches hold profiles [A, C, Z] in the [0, 1] stored space (`to_stored`).
"""
import os
import random
from pathlib import Path

import hydra
import pyrootutils
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from cloudweaver.data.collate import channel_names_collate
from cloudweaver.data.constants import CS_VARS
from cloudweaver.data.transforms import TransformsWrapper
from cloudweaver.utils.seeding import derive_seed, seeded_draws

root = pyrootutils.find_root(search_from=__file__, indicator=[".git", ".env"])

# argparse split name -> FDLDataset `split`
SPLIT_KEYS = {"train": "train", "valid": "validation", "test": "test"}

# the conditioner grid (FDL's 256 x 256 patch)
IMG = 256


# the released model (scripts/export_checkpoint.py), from the Hugging Face hub on first use
CHECKPOINT = root / "checkpoints" / "cloudweaver_fdl.pt"
HF_REPO = "NewtNewt/CloudWeaver"


def checkpoint_path(ckpt=None):
    """`ckpt`, else the release checkpoint, downloaded into checkpoints/ if missing."""
    if ckpt:
        if not Path(ckpt).is_file():
            raise FileNotFoundError(f"missing checkpoint: {ckpt}")
        return Path(ckpt)
    if not CHECKPOINT.is_file():
        from huggingface_hub import hf_hub_download
        hf_hub_download(HF_REPO, CHECKPOINT.name, local_dir=CHECKPOINT.parent)
    return CHECKPOINT


# --------------------------------------------------------------------------- loading
def load_cfg(overrides=()):
    """`configs/train.yaml` composed outside a Hydra run (data from `paths.fdl_dir`)."""
    from hydra import compose, initialize_config_dir
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)
    os.environ.setdefault("PROJECT_ROOT", str(root))
    with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.3"):
        cfg = compose("train.yaml", overrides=[f"paths.output_dir={root / 'logs' / 'eval'}",
                                               *overrides])
    return cfg


def load_model(ckpt=None, device="cpu", instance_overrides=None, overrides=(), method=None,
               steps=None):
    """The model of `configs/model/cloudweaver.yaml` with a checkpoint's weights (default: the
    release one) -> (cfg, module in eval mode, checkpoint path). `instance_overrides` are merged
    into `cfg.model.instance` (kernel choices only, e.g. `cudnn_sdp`). `method` / `steps` set the
    ODE solver (default: the config's).
    """
    ckpt = checkpoint_path(ckpt)
    cfg = load_cfg(overrides)
    if instance_overrides:
        cfg.model.instance = OmegaConf.merge(cfg.model.instance, instance_overrides)
    model = hydra.utils.instantiate(cfg.model.instance, metrics=None).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(state["state_dict"], strict=False)
    net_missing = [k for k in missing if k.startswith(("denoiser.", "conditioner."))]
    if net_missing or unexpected:
        raise RuntimeError(f"{ckpt}: missing {net_missing[:5]}, unexpected {unexpected[:5]}")
    model.eval()
    if method is not None:
        model.method = method
    if steps is not None:
        model.steps = steps
    print(f"checkpoint : {ckpt} (epoch {state.get('epoch')}, step {state.get('global_step')})")
    print(f"sampling   : method={model.method} steps={model.steps} "
          f"channels={model.gen_channels}")
    return cfg, model, ckpt


class CompiledUnderAutocast(torch.nn.Module):
    """Compiled denoiser for the autocast passes, eager for `generate`'s fp32 last pass (a graph
    compiled for that pass crashed 4-GPU H100 sweeps).
    """

    def __init__(self, denoiser):
        super().__init__()
        self.eager = denoiser
        self.compiled = torch.compile(denoiser, dynamic=False)

    def forward(self, z, *args, **kwargs):
        net = self.compiled if torch.is_autocast_enabled(z.device.type) else self.eager
        return net(z, *args, **kwargs)

    def __getattr__(self, name):        # canvas and the like
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("eager"), name)


def detect_hardware(device):
    """The `configs/hardware/` entry for this GPU's name; "none" if there is none."""
    name = torch.cuda.get_device_name(device)
    for key, hw in (("H100", "h100"), ("A100", "a100")):
        if key in name:
            return hw
    print(f"hardware   : no configs/hardware/ entry for {name!r}, torch defaults")
    return "none"


def load_hardware(name, device):
    """`configs/hardware/<name>.yaml` -> (name, cfg). "auto": from the GPU name; "none": torch's
    defaults; "deterministic": bitwise repeatable on one GPU.
    """
    if name == "auto":
        name = detect_hardware(device) if device.type == "cuda" else "none"
    if name == "none":
        return name, OmegaConf.create({})
    return name, OmegaConf.load(root / "configs" / "hardware" / f"{name}.yaml")


# ----------------------------------------------------------------------------------- data
def rank_world():
    """(rank, world_size) from SLURM_PROCID / SLURM_NTASKS, else RANK / WORLD_SIZE, else (0, 1)."""
    rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", 0)))
    world_size = int(os.environ.get("SLURM_NTASKS", os.environ.get("WORLD_SIZE", 1)))
    return rank, world_size


def local_device(device_arg, rank):
    """This rank's GPU: SLURM_LOCALID mod the visible devices."""
    if device_arg != "cuda" or not torch.cuda.is_available():
        return torch.device(device_arg)
    local_id = int(os.environ.get("SLURM_LOCALID", rank))
    return torch.device(f"cuda:{local_id % torch.cuda.device_count()}")


def build_dataset(cfg, split):
    """The run's dataset for `split` (a cfg.data.datasets key), with its transforms."""
    # instantiate the transforms (the datamodule does it in training)
    transforms = TransformsWrapper(hydra.utils.instantiate(cfg.data.transforms.get(split)))
    return hydra.utils.instantiate(cfg.data.datasets.get(split))(transforms=transforms)


def build_loader(cfg, split, batch_size, num_workers=0, max_samples=None, rank=0,
                 world_size=1, subset_seed=None):
    """Sequential loader over this rank's contiguous shard of the split -> (loader, n, indices).

    `indices` are the dataset rows in loader order. `max_samples` caps the split to a prefix, or
    with `subset_seed` to a sorted seeded draw (the parquet is tile-sorted: a prefix is one region).
    """
    dataset = build_dataset(cfg, split)
    n_total = len(dataset)
    rows = range(n_total)
    if max_samples is not None:
        n_total = min(max_samples, n_total)
        rows = (sorted(random.Random(subset_seed).sample(range(len(dataset)), n_total))
                if subset_seed is not None else range(n_total))
    elif subset_seed is not None:
        raise ValueError("subset_seed needs max_samples")
    bounds = [n_total * r // world_size for r in range(world_size + 1)]
    indices = list(rows[bounds[rank]:bounds[rank + 1]])
    print(f"split {split!r} ({SPLIT_KEYS[split]}): {n_total} samples"
          + (f", rank {rank}/{world_size} -> rows [{bounds[rank]}, {bounds[rank + 1]})"
             if world_size > 1 else ""))
    loader = DataLoader(
        dataset, batch_size=batch_size, sampler=indices, shuffle=False,
        num_workers=num_workers, drop_last=False, pin_memory=True,
        collate_fn=channel_names_collate,
    )
    return loader, len(indices), indices


# ------------------------------------------------------------------------------- sampling
def member_seeds(seed, sample_ids, members):
    """`derive_seed(seed, sample_id, member)` for every (member, sample), member-major."""
    return [derive_seed(seed, i, k) for k in members for i in sample_ids]


def member_noise(sample_ids, members, shape, seed, device):
    """Unit initial noise [len(members) * B, *shape], member-major, one generator per
    (seed, sample_id, member) (`member_seeds`); `seed < 0` uses the global RNG.
    """
    if seed < 0:
        return torch.randn(len(members) * len(sample_ids), *shape, device=device)
    return seeded_draws(member_seeds(seed, sample_ids.tolist(), members), shape, device)


def pad_batch(batch, size):
    """Repeat the last sample up to `size` rows, so a compiled model sees one batch shape."""
    b = len(batch["sample_id"])
    if b >= size:
        return batch
    return {k: (torch.cat([v, v[-1:].expand(size - b, *v.shape[1:])])
                if torch.is_tensor(v) and v.dim() and v.shape[0] == b else v)
            for k, v in batch.items()}


@torch.no_grad()
def sample_batch(module, batch, n_ensemble, member_chunk, seed, autocast_ctx, pad_to=None,
                 temperature=1.0):
    """`n_ensemble` curtains per sample -> [N, B, C, Z, A_full] (fp32).

    The conditioning is encoded once; `member_chunk` members are solved per ODE call (B *
    member_chunk curtains). `pad_to` pads a partial batch (`pad_batch`). `temperature` scales the
    initial noise.
    """
    n_real = len(batch["sample_id"])
    if pad_to:
        batch = pad_batch(batch, pad_to)
    with autocast_ctx:
        cond, cond_mask = module.encode_cond(batch)
    B = cond.shape[0]
    shape = (module.out_channels, *module.img_size)
    out = []
    for lo in range(0, n_ensemble, member_chunk):
        members = range(lo, min(lo + member_chunk, n_ensemble))
        k = len(members)
        # generate() only scales noise it draws itself
        z = temperature * module.noise_scale * member_noise(batch["sample_id"], members, shape, seed,
                                              cond.device)
        with autocast_ctx:
            x = module.generate(cond.repeat(k, 1, 1), cond_mask.repeat(k, 1), z=z)
        out.append(x.float().view(k, B, *x.shape[1:])[:, :n_real])
    return torch.cat(out, dim=0)


# ---------------------------------------------------------------------------- .pt caches
def norm_spec(name):
    """CS_VARS ``(mode, lo, hi)`` -> the ``.pt`` normalization spec for one variable."""
    mode, lo, hi = CS_VARS[name]["norm"]
    if mode == "linear":
        return {"type": "minmax_linear", "lo": float(lo), "hi": float(hi)}
    if mode == "log":
        return {"type": "minmax_log", "lo": float(lo), "hi": float(hi)}
    raise ValueError(f"unknown CS_VARS norm mode {mode!r} for {name!r}")


def to_stored(x, dtype=torch.float32):
    """[..., C, Z, A] in NormalizeCloudSat's [-1, 1] -> [..., A, C, Z] in the [0, 1] stored space."""
    x = ((x.float() + 1.0) / 2.0).clamp(0.0, 1.0).movedim(-1, -3)
    return x.contiguous().to(dtype).cpu()


def shard_path(out, rank, world_size):
    return out.with_name(f"{out.stem}.rank{rank}of{world_size}{out.suffix}")


# lists kept per variable / level, never per overpass
_PER_FILE_KEYS = {"channel_names", "variables", "units", "quantile_levels"}


def merge_shards(out, world_size):
    """Combine the rank shards into `out`, sorted by `patch_idx`, as one single-process run would write it.

    Per-overpass lists are concatenated, `n_samples` / `n_overpass` summed, `timing` kept per rank,
    the rest taken from shard 0.
    """
    paths = [shard_path(out, r, world_size) for r in range(world_size)]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing shard(s), cannot merge: {missing}")
    shards = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    order = torch.argsort(torch.cat([s["patch_idx"] for s in shards])).tolist()

    merged = dict(shards[0])
    for key, value in shards[0].items():
        if key in _PER_FILE_KEYS:
            continue
        if isinstance(value, list) and len(value) == shards[0]["n_overpass"]:
            flat = sum((s[key] for s in shards), [])
            merged[key] = [flat[i] for i in order]
        elif torch.is_tensor(value) and value.ndim and len(value) == shards[0]["n_overpass"]:
            merged[key] = torch.cat([s[key] for s in shards])[order]
    for key in ("n_samples", "n_overpass"):
        merged[key] = sum(s[key] for s in shards)
    if "timing" in merged:
        merged["timing"] = [s.get("timing") for s in shards]          # one entry per rank

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, out)
    for p in paths:
        p.unlink()
    print(f"merged {world_size} shards -> {merged['n_overpass']} overpass slices "
          f"from {merged['n_samples']} samples -> {out}")
