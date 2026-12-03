"""The in-training metric (`MaskedMAE`) and the Inception features of the curtain KID
(`cloudweaver.evaluate.score`)."""
import math

import torch
from torch import nn
from torchmetrics import Metric

from cloudweaver.model.masking import extract_valid_curtain


class MaskedMAE(Metric):
    def __init__(self, extractor=extract_valid_curtain, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.extractor = extractor
        self.add_state("sum_abs_error", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, pred, target):
        for p, t in self.extractor(pred, target):
            self.sum_abs_error += torch.sum(torch.abs(p - t))
            self.total += p.numel()

    def compute(self):
        return self.sum_abs_error / self.total if self.total > 0 else torch.tensor(0.0)


def window_starts(A, window, stride):
    """Window origins covering [0, A) with no padding: `stride` apart, the last one flush right.
    A curtain shorter than `window` is one window of its own width."""
    if A <= window:
        return [0]
    n = math.ceil((A - window) / stride) + 1
    return [min(i * stride, A - window) for i in range(n)]


class InceptionFeatures(nn.Module):
    """Frozen torch-fidelity Inception v3 (the FID network, 2048-d), always fp32.

    `forward(curtain [A, Z] in [-1, 1], window, stride)` -> [n_win, 2048]: each window as a grey
    uint8 image (high altitude on top) on 3 channels. The paper's KID: window = stride = the
    canvas, the whole curtain as one image.
    """
    feature_dim = 2048

    def __init__(self):
        super().__init__()
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
        self.net = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True):
        return super().train(False)

    def forward(self, curtain, window, stride):
        v = ((curtain.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)    # [A, Z]
        wins = torch.stack([v[s:s + window].T.flip(0) for s in window_starts(len(v), window, stride)])
        wins = wins[:, None].expand(-1, 3, -1, -1).contiguous()
        with torch.autocast(device_type=v.device.type, enabled=False):
            return self.net(wins)[0]
