"""`MaskedMAE` over `extract_valid_curtain`: the curtain cropped to each sample's `raw_W`,
optionally physical units (the inverse normalization) and in-cloud cells only."""
import pytest
import torch

from cloudweaver.data.transforms import NormalizeCloudSat
from cloudweaver.model.masking import extract_valid_curtain
from cloudweaver.model.metrics import MaskedMAE


def _batch(seed=0, B=2, L=6, N=12, raw_w=(12, 5)):
    g = torch.Generator().manual_seed(seed)
    pred = torch.rand(B, 1, L, N, generator=g) * 2 - 1
    target = torch.rand(B, 1, L, N, generator=g) * 2 - 1
    return pred, {"value": target, "raw_W": torch.tensor(raw_w), "channel_names": ["iwc"]}


def test_crops_to_raw_w():
    pred, y = _batch()
    m = MaskedMAE(extractor=extract_valid_curtain)
    m.update(pred, y)
    want = torch.cat([(pred[0] - y["value"][0]).abs().flatten(),
                      (pred[1, ..., :5] - y["value"][1, ..., :5]).abs().flatten()]).mean()
    assert m.compute().item() == pytest.approx(want.item(), rel=1e-6)


def test_padding_does_not_count():
    pred, y = _batch()
    pred2 = pred.clone()
    pred2[1, ..., 5:] += 100.0                       # past sample 1's raw_W
    a, b = MaskedMAE(extractor=extract_valid_curtain), MaskedMAE(extractor=extract_valid_curtain)
    a.update(pred, y)
    b.update(pred2, y)
    assert a.compute().item() == b.compute().item()


def test_physical_units_and_in_cloud():
    pred, y = _batch()
    y["value"][:, :, :3] = -1.0                      # the top 3 levels clear sky
    phys = MaskedMAE(extractor=lambda p, t: extract_valid_curtain(
        p, t, target_transform=NormalizeCloudSat()))
    cloud = MaskedMAE(extractor=lambda p, t: extract_valid_curtain(
        p, t, channel=0, in_cloud=True, target_transform=NormalizeCloudSat()))
    phys.update(pred, y)
    cloud.update(pred, y)
    assert phys.compute() > 0 and cloud.compute() > 0
    assert cloud.total < phys.total                  # clear-sky cells left out


def test_reset():
    m = MaskedMAE(extractor=extract_valid_curtain)
    m.update(*_batch())
    m.reset()
    assert m.total.item() == 0
