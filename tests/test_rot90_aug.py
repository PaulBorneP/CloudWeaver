"""`Conditioner`'s rot90 training augmentation: every sample is rotated by k*90 deg,
k ~ U{0,1,2,3}, before the backbone and rotated back after, so token selection and the
target never see it. Off in eval mode."""
import pytest
import torch

from cloudweaver.model.network.conditioner import Conditioner


class _RecordingBackbone(torch.nn.Module):
    """Pixel-wise (so rotation-equivariant) backbone that records what it was fed."""

    def __init__(self, embed_dim):
        super().__init__()
        self.proj = torch.nn.Conv2d(embed_dim, embed_dim, 1)
        self.seen = []

    def forward(self, x):
        self.seen.append(x.detach().clone())
        return self.proj(x)


def _conditioner(rot90=True, D=4, grid=8):
    return Conditioner(_RecordingBackbone(D), embed_dim=D, grid_h=grid, grid_w=grid,
                       mask_token_len=grid * grid, rot90=rot90)


def _k_of(seen, x):
    """Quarter-turns per sample that map `x[b]` onto `seen[b]`."""
    ks = []
    for b in range(x.shape[0]):
        hits = [k for k in range(4) if torch.equal(torch.rot90(x[b], k, dims=(1, 2)), seen[b])]
        assert len(hits) == 1
        ks.append(hits[0])
    return torch.tensor(ks)


def test_features_land_back_in_input_frame():
    torch.manual_seed(0)
    c = _conditioner().train()
    x = torch.randn(16, 4, 8, 8)
    torch.testing.assert_close(c.features(x), c.backbone.proj(x))


def test_k_uniform_over_four_quarter_turns():
    torch.manual_seed(0)
    c = _conditioner().train()
    x = torch.randn(4000, 4, 8, 8)
    c.features(x)
    counts = torch.bincount(_k_of(c.backbone.seen[0], x), minlength=4).float() / len(x)
    torch.testing.assert_close(counts, torch.full((4,), 0.25), atol=0.03, rtol=0)


@pytest.mark.parametrize("mode,rot90", [("eval", True), ("train", False)])
def test_identity_when_off(mode, rot90):
    c = _conditioner(rot90=rot90)
    c.train(mode == "train")
    x = torch.randn(64, 4, 8, 8)
    c.features(x)
    assert torch.equal(c.backbone.seen[0], x)


def test_gradient_reaches_backbone():
    c = _conditioner().train()
    c.features(torch.randn(8, 4, 8, 8)).sum().backward()
    assert c.backbone.proj.weight.grad is not None


def test_non_square_grid_rejected():
    with pytest.raises(ValueError):
        Conditioner(_RecordingBackbone(4), embed_dim=4, grid_h=8, grid_w=6, mask_token_len=48)
