from typing import Sequence

import torch
import torch.nn as nn

import segmentation_models_pytorch as smp

from cloudweaver.model.network.conv_utils import set_conv_padding_mode


def _bn_to_gn(module: nn.Module, max_groups: int = 32) -> None:
    """Replace every BatchNorm2d with GroupNorm (in place), groups = the largest divisor of the
    channel count up to `max_groups`.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            num_channels = child.num_features
            num_groups = max(g for g in range(1, max_groups + 1) if num_channels % g == 0)
            setattr(module, name, nn.GroupNorm(num_groups, num_channels))
        else:
            _bn_to_gn(child, max_groups)


class UnetBackbone(nn.Module):
    """The conditioner's backbone: a full-depth smp U-Net, image [B, C, H, W] -> features
    [B, embed_dim, H, W] at input resolution.

    BatchNorm becomes GroupNorm(<= `norm_groups`; at 32 groups the features grew high-norm
    artefacts) and every conv pads by reflection. Defaults: configs/model/network/conditioner_unet.yaml.
    """

    def __init__(
        self,
        embed_dim: int,
        encoder_name: str = "resnet34",
        encoder_weights: str | None = None,
        encoder_depth: int = 5,
        decoder_channels: Sequence[int] = (256, 128, 64, 32, 32),
        in_channels: int = 17,
        padding_mode: str = "reflect",
        norm_groups: int = 4,
    ):
        super().__init__()

        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            encoder_depth=encoder_depth,
            decoder_channels=tuple(decoder_channels),
            in_channels=in_channels,
            classes=embed_dim,
            activation=None,
        )
        _bn_to_gn(self.unet, norm_groups)
        if padding_mode != "zeros":
            set_conv_padding_mode(self.unet, padding_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.unet(x)
