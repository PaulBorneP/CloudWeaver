"""The flow-matching denoiser: a cross-attention U-Net over the curtain [B, n_gen + 1, L, N].

The extra channel is the inpainting context mask. Down levels [64, 128, 256, 256] x
`layers_per_block` (ResBlock + CrossAttnLayer), mid ResBlock / CrossAttnLayer / ResBlock, up
levels with skips; no self-attention. A CrossAttnLayer: + height sin-cos map -> GN -> proj_in ->
LN -> masked cross-attention (no qkv bias, partial RoPE on q and k: query at canvas column
`w * s + (s - 1) / 2`, key at its token index) -> LN -> GEGLU FF -> proj_out, residual.
Reflect padding everywhere. The key mask is an additive -10000 bias (a boolean mask would make
a row with no real token NaN).

`from_diffusers_state_dict` converts checkpoints of the diffusers-based original, which computes
the same function (`scripts/export_checkpoint.py`).
"""
import math
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROPE_DIM, ROPE_THETA = 32, 100.0
BIAS_MASKED = -10000.0


def _conv3(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride=stride, padding=1, padding_mode="reflect")


def height_embedding(dim, n):
    """Sin-cos code of the level index 0..n-1 -> [1, dim, n, 1]: sin(k f_i) then cos(k f_i),
    f_i = 10000^(-i / (dim / 2)), in float32."""
    assert dim % 2 == 0
    freqs = 1.0 / 10000 ** (np.arange(dim // 2, dtype=np.float32) / np.float32(dim / 2))
    angles = np.outer(np.arange(n, dtype=np.float32), freqs)
    code = torch.from_numpy(np.concatenate([np.sin(angles), np.cos(angles)], axis=1))
    return code.t().reshape(1, dim, n, 1).contiguous()


def timestep_embedding(t, dim, max_period=10000):
    """Sinusoidal embedding of t [B] -> [B, dim], cos half first (diffusers' Timesteps with
    flip_sin_to_cos=True, downscale_freq_shift=0)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period)
                      * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    arg = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(arg), torch.sin(arg)], dim=-1)


def rope_tables(positions, dim, theta=ROPE_THETA):
    """`(cos, sin)` [len(positions), dim] for interleaved pairs (x0, x1), (x2, x3), ..."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = torch.outer(positions.float(), freqs)
    return (freqs.cos().repeat_interleave(2, dim=1).float(),
            freqs.sin().repeat_interleave(2, dim=1).float())


def apply_rope(x, cos, sin):
    """Rotate the first `cos.shape[-1]` channels of x [B, heads, S, head_dim] by position
    (pairs interleaved), pass the rest through."""
    d = cos.shape[-1]
    xr = x[..., :d]
    x_real, x_imag = xr.reshape(*xr.shape[:-1], -1, 2).unbind(-1)
    rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
    out = (xr.float() * cos + rotated.float() * sin).to(x.dtype)
    return out if d == x.shape[-1] else torch.cat([out, x[..., d:]], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, temb_dim, groups):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, cin, eps=1e-5)
        self.conv1 = _conv3(cin, cout)
        self.time_emb_proj = nn.Linear(temb_dim, cout)
        self.norm2 = nn.GroupNorm(groups, cout, eps=1e-5)
        self.conv2 = _conv3(cout, cout)
        self.conv_shortcut = nn.Conv2d(cin, cout, 1) if cin != cout else None

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_emb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return (x if self.conv_shortcut is None else self.conv_shortcut(x)) + h


class CrossAttention(nn.Module):
    def __init__(self, dim, cond_dim, heads):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(cond_dim, dim, bias=False)
        self.to_v = nn.Linear(cond_dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x, cond, bias, q_rope, k_rope):
        B, S, C = x.shape
        hd = C // self.heads
        q = self.to_q(x).view(B, S, self.heads, hd).transpose(1, 2)
        k = self.to_k(cond).view(B, -1, self.heads, hd).transpose(1, 2)
        v = self.to_v(cond).view(B, -1, self.heads, hd).transpose(1, 2)
        q, k = apply_rope(q, *q_rope), apply_rope(k, *k_rope)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.to_out(out.transpose(1, 2).reshape(B, S, C).to(q.dtype))


class CrossAttnLayer(nn.Module):
    def __init__(self, dim, cond_dim, heads, groups, ff_mult=4):
        super().__init__()
        self.norm = nn.GroupNorm(groups, dim, eps=1e-6)
        self.proj_in = nn.Conv2d(dim, dim, 1)
        self.ln_attn = nn.LayerNorm(dim)
        self.attn = CrossAttention(dim, cond_dim, heads)
        self.ln_ff = nn.LayerNorm(dim)
        self.ff_in = nn.Linear(dim, dim * ff_mult * 2)       # GEGLU: value and gate
        self.ff_out = nn.Linear(dim * ff_mult, dim)
        self.proj_out = nn.Conv2d(dim, dim, 1)

    def forward(self, x, pe, cond, bias, q_rope, k_rope):
        B, C, H, W = x.shape
        # the height map positions the query on the level axis; it is part of the residual
        x = x + pe.to(x.dtype)
        h = self.proj_in(self.norm(x)).permute(0, 2, 3, 1).reshape(B, H * W, C)
        h = h + self.attn(self.ln_attn(h), cond, bias, q_rope, k_rope)
        a, gate = self.ff_in(self.ln_ff(h)).chunk(2, dim=-1)
        h = h + self.ff_out(a * F.gelu(gate))
        h = h.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        return self.proj_out(h) + x


class Level(nn.Module):
    """One U-Net resolution: `n` x (ResBlock + CrossAttnLayer) and an optional resample."""

    def __init__(self, cins, cout, temb_dim, cond_dim, heads, groups, resample=None):
        super().__init__()
        self.resnets = nn.ModuleList(ResBlock(c, cout, temb_dim, groups) for c in cins)
        self.attns = nn.ModuleList(CrossAttnLayer(cout, cond_dim, heads, groups) for _ in cins)
        if resample == "down":
            self.resample = _conv3(cout, cout, stride=2)
        elif resample == "up":
            self.resample = _conv3(cout, cout)
        else:
            self.resample = None


class Mid(nn.Module):
    def __init__(self, dim, temb_dim, cond_dim, heads, groups):
        super().__init__()
        self.resnet1 = ResBlock(dim, dim, temb_dim, groups)
        self.attn = CrossAttnLayer(dim, cond_dim, heads, groups)
        self.resnet2 = ResBlock(dim, dim, temb_dim, groups)


class CurtainUNet(nn.Module):
    def __init__(self, sample_size, in_channels, out_channels, cross_attention_dim,
                 block_out_channels=(64, 128, 256, 256), layers_per_block=2, heads=2,
                 norm_groups=4):
        super().__init__()
        self.sample_size = tuple(int(v) for v in sample_size)
        ch = list(block_out_channels)
        n_levels = len(ch)
        h0, w0 = self.sample_size
        if h0 % 2 ** (n_levels - 1) or w0 % 2 ** (n_levels - 1):
            raise ValueError(f"canvas {self.sample_size} must divide by {2 ** (n_levels - 1)}")
        self.temb_in = ch[0]
        temb_dim = 4 * ch[0]
        self.time_embedding = nn.Module()
        self.time_embedding.linear_1 = nn.Linear(ch[0], temb_dim)
        self.time_embedding.linear_2 = nn.Linear(temb_dim, temb_dim)
        self.conv_in = _conv3(in_channels, ch[0])
        args = (temb_dim, cross_attention_dim, heads, norm_groups)

        self.down = nn.ModuleList()
        cin = ch[0]
        for i, c in enumerate(ch):
            self.down.append(Level([cin] + [c] * (layers_per_block - 1), c, *args,
                                   resample="down" if i < n_levels - 1 else None))
            cin = c
        self.mid = Mid(ch[-1], *args)

        # skip channels, in the order the down path produces them (conv_in first)
        skips = [ch[0]] + [c for i, c in enumerate(ch)
                           for _ in range(layers_per_block + (i < n_levels - 1))]
        self.up = nn.ModuleList()
        prev = ch[-1]
        for i, c in enumerate(reversed(ch)):
            cins = []
            for _ in range(layers_per_block + 1):
                cins.append(prev + skips.pop())
                prev = c
            self.up.append(Level(cins, c, *args, resample="up" if i < n_levels - 1 else None))
        self.norm_out = nn.GroupNorm(norm_groups, ch[0], eps=1e-5)
        self.conv_out = _conv3(ch[0], out_channels)

        # per level: the height map [1, C, H, 1] and the RoPE tables (queries at the canvas
        # columns their stride pools, keys at the token index)
        k_pos = torch.arange(w0, dtype=torch.float32)
        for lvl, c in enumerate(ch):
            s = 2 ** lvl
            self.register_buffer(f"height_pe_{lvl}", height_embedding(c, h0 // s),
                                 persistent=False)
            eff = min(ROPE_DIM, c // heads)
            eff -= eff % 2
            col = torch.arange(w0 // s, dtype=torch.float32) * s + (s - 1) / 2.0
            for name, pos in (("q", col.repeat(h0 // s)), ("k", k_pos)):
                cos, sin = rope_tables(pos, eff)
                self.register_buffer(f"rope_{name}_cos_{lvl}", cos, persistent=False)
                self.register_buffer(f"rope_{name}_sin_{lvl}", sin, persistent=False)

    @property
    def canvas(self):
        """(levels, along-track) of the generated curtain."""
        return self.sample_size

    def _level(self, lvl):
        """(height map, query RoPE, key RoPE) of resolution level `lvl`."""
        g = lambda n: getattr(self, f"rope_{n}_{lvl}")        # noqa: E731
        return getattr(self, f"height_pe_{lvl}"), (g("q_cos"), g("q_sin")), (g("k_cos"), g("k_sin"))

    def forward(self, z, t, cond, cond_mask=None):
        """`z` [B, C_in, L, N], `t` [B] (or a scalar), tokens `cond` [B, N, D], key-padding
        mask `cond_mask` [B, N] (True = real token; None attends to every token) ->
        [B, C_out, L, N]."""
        B = z.shape[0]
        t = torch.as_tensor(t, device=z.device).reshape(-1).expand(B)
        temb = timestep_embedding(t, self.temb_in).to(z.dtype)
        temb = self.time_embedding.linear_2(F.silu(self.time_embedding.linear_1(temb)))
        bias = (None if cond_mask is None else
                ((1 - cond_mask.to(z.dtype)) * BIAS_MASKED)[:, None, None, :])

        h = self.conv_in(z)
        skips = [h]
        for lvl, level in enumerate(self.down):
            pe, q_rope, k_rope = self._level(lvl)
            for res, att in zip(level.resnets, level.attns):
                h = att(res(h, temb), pe, cond, bias, q_rope, k_rope)
                skips.append(h)
            if level.resample is not None:
                h = level.resample(h)
                skips.append(h)
        pe, q_rope, k_rope = self._level(len(self.down) - 1)
        h = self.mid.resnet1(h, temb)
        h = self.mid.resnet2(self.mid.attn(h, pe, cond, bias, q_rope, k_rope), temb)
        for i, level in enumerate(self.up):
            pe, q_rope, k_rope = self._level(len(self.up) - 1 - i)
            for res, att in zip(level.resnets, level.attns):
                h = att(res(torch.cat([h, skips.pop()], dim=1), temb), pe, cond, bias,
                        q_rope, k_rope)
            if level.resample is not None:
                h = level.resample(F.interpolate(h, scale_factor=2.0, mode="nearest"))
        return self.conv_out(F.silu(self.norm_out(h)))


# DiffusersDenoiser state_dict key -> CurtainUNet's, in order (first match wins)
_KEY_MAP = (
    (r"^down_blocks\.(\d+)\.downsamplers\.0\.conv\.", r"down.\1.resample."),
    (r"^up_blocks\.(\d+)\.upsamplers\.0\.conv\.", r"up.\1.resample."),
    (r"^down_blocks\.(\d+)\.resnets\.", r"down.\1.resnets."),
    (r"^up_blocks\.(\d+)\.resnets\.", r"up.\1.resnets."),
    (r"^down_blocks\.(\d+)\.attentions\.", r"down.\1.attns."),
    (r"^up_blocks\.(\d+)\.attentions\.", r"up.\1.attns."),
    (r"^mid_block\.resnets\.0\.", r"mid.resnet1."),
    (r"^mid_block\.resnets\.1\.", r"mid.resnet2."),
    (r"^mid_block\.attentions\.0\.", r"mid.attn."),
    (r"^conv_norm_out\.", r"norm_out."),
)
_LAYER_MAP = (
    (r"\.transformer_blocks\.0\.norm1\.", ".ln_attn."),
    (r"\.transformer_blocks\.0\.norm3\.", ".ln_ff."),
    (r"\.transformer_blocks\.0\.attn1\.to_out\.0\.", ".attn.to_out."),
    (r"\.transformer_blocks\.0\.attn1\.", ".attn."),
    (r"\.transformer_blocks\.0\.ff\.net\.0\.proj\.", ".ff_in."),
    (r"\.transformer_blocks\.0\.ff\.net\.2\.", ".ff_out."),
)


def from_diffusers_state_dict(sd):
    """A diffusers `UNet2DConditionModel` denoiser state_dict -> CurtainUNet's (conditioner keys stripped
    first; an unknown key raises).
    """
    out = {}
    for key, val in sd.items():
        new = key
        for pat, rep in _KEY_MAP:
            new, n = re.subn(pat, rep, new)
            if n:
                break
        for pat, rep in _LAYER_MAP:
            new, n = re.subn(pat, rep, new)
            if n:
                break
        if ".transformer_blocks." in new:
            raise KeyError(f"no CurtainUNet name for {key}")
        out[new] = val
    return out
