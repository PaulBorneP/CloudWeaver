import torch.nn as nn

VALID_PADDING_MODES = ("zeros", "reflect", "replicate", "circular")


def set_conv_padding_mode(module: nn.Module, mode: str) -> None:
    """Set `padding_mode` on every padding `nn.Conv2d` in `module` (only the border fill changes,
    not shapes or parameters).
    """
    if mode not in VALID_PADDING_MODES:
        raise ValueError(f"padding_mode must be one of {VALID_PADDING_MODES}, got {mode}")
    for m in module.modules():
        if isinstance(m, nn.Conv2d) and any(p > 0 for p in m.padding):
            m.padding_mode = mode
