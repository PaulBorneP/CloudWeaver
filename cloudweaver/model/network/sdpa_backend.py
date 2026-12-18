"""cuDNN attention for the denoiser: the key-padding mask's additive bias rules FlashAttention
out, and PyTorch would fall back to the ~3x slower mem-efficient kernel; cuDNN accepts the bias.
`enable_cudnn_sdp` turns it on process-wide, `sdpa_priority_ctx` puts it first (around the
denoiser's forward; the backward follows the forward's kernel).
"""
from __future__ import annotations

import contextlib

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

# cuDNN first, then the usual order
_PRIORITY = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]


def enable_cudnn_sdp(enabled: bool = True) -> None:
    """Enable/disable the cuDNN SDPA backend process-wide (idempotent)."""
    torch.backends.cuda.enable_cudnn_sdp(enabled)


def sdpa_priority_ctx(enabled: bool):
    """Prefer the cuDNN SDPA kernel inside, if `enabled`."""
    if not enabled:
        return contextlib.nullcontext()
    return sdpa_kernel(_PRIORITY, set_priority=True)
