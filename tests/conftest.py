"""Shared builders for the flow-matching tests.

`reference_module()` is a tiny FM `Module` with the released method (RoPE, masked
cross-attention, one cross-attention per layer, no self-attention, reflect padding,
inpainting) at toy widths, and `reference_batch()` a matching batch. `tests/make_fm_reference.py` saves both, with the
model's outputs, to `tests/fixtures/fm_reference.pt`; `test_fm_reference.py` rebuilds the
model here from the current code, loads the saved weights and checks the outputs. When a
refactor changes the constructors, this file is the one place to follow it: every test
builds its Module through `tiny_module` (root flags, toy sizes) or `reference_module`.

The fixture was written by the research code this repository was cut from, for the FDL case: overpass-mask token selection, iwc, with the patched diffusers denoiser; its
denoiser weights were then renamed to CurtainUNet's (`curtain_unet.from_diffusers_state_dict`),
which computes the same function.
"""
import torch

CASES = ("fdl",)

# toy sizes: curtain LEVELS x WIDTH, conditioner grid GRID x GRID with D-dim tokens
LEVELS, WIDTH, GRID, D, IN_CH, B = 8, 32, 32, 16, 4, 3

_CHANNELS = {"fdl": ("iwc",)}


# The root config's `model.instance` values (configs/model/cloudweaver.yaml), less the
# channels. cudnn_sdp off: CPU tests.
ROOT_FLAGS = dict(
    P_mean=-0.8, P_std=1.0, t_eps=5e-2, noise_scale=0.7,
    sampling_method="heun", num_sampling_steps=3, eval_seed=0,
    cudnn_sdp=False, inpainting_prob=0.5, inp_tau_frac=0.2, ema_decay=0.9999,
)


def tiny_denoiser(n_gen=1, levels=LEVELS, width=WIDTH, cross_attention_dim=D):
    """`configs/model/cloudweaver.yaml`'s CurtainUNet at two levels and toy widths, + the
    inpainting mask channel."""
    from cloudweaver.model.network.curtain_unet import CurtainUNet

    return CurtainUNet((levels, width), n_gen + 1, n_gen, cross_attention_dim,
                       block_out_channels=(16, 32), layers_per_block=1, heads=2, norm_groups=4)


def reference_conditioner():
    """`configs/model/network/conditioner_unet.yaml` at toy widths: smp U-Net backbone
    (GroupNorm 4, reflect padding) at input resolution, one token slot per curtain column."""
    from cloudweaver.model.network.conditioner import Conditioner
    from cloudweaver.model.network.unet_backbone import UnetBackbone

    backbone = UnetBackbone(
        embed_dim=D, encoder_name="resnet18", encoder_weights=None, encoder_depth=2,
        decoder_channels=(16, 8), norm_groups=4, in_channels=IN_CH, padding_mode="reflect")
    # smp builds all four resnet stages whatever the depth; drop the three a depth-2
    # encoder never runs, so the fixture doesn't carry 10 M dead weights
    del backbone.unet.encoder.layer2, backbone.unet.encoder.layer3, backbone.unet.encoder.layer4
    return Conditioner(backbone, embed_dim=D, grid_h=GRID, grid_w=GRID,
                       mask_token_len=WIDTH, rot90=True)


def reference_module(case="fdl", seed=0):
    """The root config's method on the toy networks, seeded, eval mode."""
    from cloudweaver.model.flow_matching_module import Module

    torch.manual_seed(seed)
    channels = _CHANNELS[case]
    return Module(
        denoiser=tiny_denoiser(len(channels)), conditioner=reference_conditioner(),
        optimizer=None, metrics=None, channels=channels, **ROOT_FLAGS,
    ).eval()


class IdentityBackbone(torch.nn.Module):
    """Feature map straight from the image (through a 1x1 conv), so token values are
    predictable."""

    def __init__(self, embed_dim):
        super().__init__()
        self.proj = torch.nn.Conv2d(embed_dim, embed_dim, 1)

    def forward(self, x):
        return self.proj(x)


def identity_conditioner(embed_dim=D, grid=6, mask_token_len=12, **kw):
    """A real `Conditioner` on `IdentityBackbone`: the image has `embed_dim` channels."""
    from cloudweaver.model.network.conditioner import Conditioner

    return Conditioner(IdentityBackbone(embed_dim), embed_dim=embed_dim, grid_h=grid,
                       grid_w=grid, mask_token_len=mask_token_len, **kw)


class TokenConditioner(torch.nn.Module):
    """Stands in for the Conditioner: the batch's `image` already is the token sequence
    `[B, width, D]`, every token real. `trainable` puts a Linear on it."""

    def __init__(self, width, embed_dim=D, trainable=False):
        super().__init__()
        self.mask_token_len = width
        self.proj = torch.nn.Linear(embed_dim, embed_dim) if trainable else None

    def forward(self, x, overpass_mask=None):
        tokens = x if self.proj is None else self.proj(x)
        return tokens, torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)


def tiny_module(conditioner=None, channels=("iwc",), levels=8, width=16, seed=0,
                optimizer=None, **kw):
    """The root method (`ROOT_FLAGS`) on a toy `levels x width` curtain; `kw` overrides
    any flag. The default conditioner is a `TokenConditioner`, so `cond` tokens are
    `[B, width, D]`. Train mode, as built."""
    from cloudweaver.model.flow_matching_module import Module

    torch.manual_seed(seed)
    flags = {**ROOT_FLAGS, **kw}
    return Module(
        denoiser=tiny_denoiser(len(channels), levels, width),
        conditioner=TokenConditioner(width) if conditioner is None else conditioner,
        optimizer=optimizer, metrics=None, channels=channels, **flags)


def _track(n, offset):
    """Row-major flat pixel indices of a slanted `n`-pixel track on the GRID x GRID grid."""
    rows = torch.arange(n) * GRID // max(n, 1)
    cols = (offset + torch.arange(n) // 2) % GRID
    return rows * GRID + cols


def reference_batch(case="fdl", seed=0):
    """A batch of B samples with ragged curtain lengths (one fills the canvas), clear-sky
    floor at -1 and padding filled, as `NormalizeCloudSat(pad_nan=False)` emits it."""
    g = torch.Generator().manual_seed(seed)
    channels = _CHANNELS[case]
    lengths = [20, WIDTH, 9]
    image = torch.randn(B, IN_CH, GRID, GRID, generator=g)
    mask = torch.zeros(B, GRID * GRID)
    for b, n in enumerate(lengths):
        mask[b, _track(n, offset=5 * b)] = 1.0
    raw_w = torch.as_tensor([int(m.sum()) for m in mask])
    cloud = torch.rand(B, len(channels), LEVELS, WIDTH, generator=g) * 1.6 - 0.6
    target = torch.where(cloud > 0.2, cloud, torch.full_like(cloud, -1.0))
    target = torch.where(torch.arange(WIDTH) < raw_w.view(-1, 1, 1, 1), target,
                         torch.full_like(target, -1.0))
    batch = {
        "image": image,
        "overpass_mask": mask.view(B, GRID, GRID),
        "target": target,
        "raw_W": raw_w,
        "sample_id": torch.as_tensor([11, 4242, 100000]),
        "channel_names": list(channels),
    }
    return batch


@torch.no_grad()
def reference_outputs(module, batch, seed=0):
    """Every output the fixture pins: conditioning, one denoiser pass with a ragged mask and
    inpainting context, the seeded val loss, and Euler / Heun generation with and without
    context."""
    g = torch.Generator().manual_seed(seed + 1)
    n_gen = module.out_channels
    out = {}
    cond, key_mask = module.encode_cond(batch)
    out["cond"], out["key_mask"] = cond, key_mask
    z = torch.randn(B, n_gen, LEVELS, WIDTH, generator=g)
    t = torch.rand(B, generator=g)
    ctx = (torch.rand(B, 1, 1, WIDTH, generator=g) < 0.3).float()
    out["denoise"] = module.denoise(z, t, cond, ctx, key_mask)
    ids = batch["sample_id"]
    out["fm_loss"] = module.fm_loss(batch, cond=(cond, key_mask), ids=ids)
    known = module.target_channels(batch)
    for method in ("euler", "heun"):
        module.method, module.steps = method, 3
        out[f"generate_{method}"] = module.generate(cond, key_mask, ids=ids)
        out[f"generate_{method}_known"] = module.generate(
            cond, key_mask, known=known, known_mask=ctx, ids=ids)
    module.method, module.steps = "heun", 3
    return out
