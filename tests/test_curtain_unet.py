"""`CurtainUNet`, the denoiser: the key mask (padding never reaches the output, a row with no
real token stays finite), gradients, and the parameter names the optimizer config relies on.
Its equivalence to the patched diffusers U-Net the released model was trained as is what
`test_fm_reference.py` checks: the fixture's outputs were computed by that network."""
import torch

from cloudweaver.model.network.curtain_unet import CurtainUNet

CANVAS, D = (8, 32), 16
CH = (16, 32, 32)


def _net(n_gen=1):
    torch.manual_seed(0)
    return CurtainUNet(CANVAS, n_gen + 1, n_gen, D, block_out_channels=CH, layers_per_block=2,
                       heads=2, norm_groups=4).eval()


def _inputs(n_gen=1, lengths=(20, 32, 5)):
    g = torch.Generator().manual_seed(1)
    B = len(lengths)
    z = torch.randn(B, n_gen + 1, *CANVAS, generator=g)
    t = torch.rand(B, generator=g)
    cond = torch.randn(B, CANVAS[1], D, generator=g)
    mask = torch.arange(CANVAS[1])[None] < torch.as_tensor(lengths)[:, None]
    return z, t, cond * mask[..., None], mask       # zero padding, as Conditioner emits


def test_padding_cannot_reach_output():
    new = _net()
    z, t, cond, mask = _inputs()
    noisy = cond + 3 * torch.randn_like(cond) * (~mask)[..., None]
    with torch.no_grad():
        torch.testing.assert_close(new(z, t, cond, mask), new(z, t, noisy, mask), atol=1e-5, rtol=0)


def test_no_real_token_stays_finite():
    """A curtain with no pixel on the grid (all padding): the additive bias keeps the row
    finite, where a boolean SDPA mask would give NaN."""
    new = _net()
    z, t, cond, mask = _inputs(lengths=(0, 3, 32))
    with torch.no_grad():
        assert torch.isfinite(new(z, t, cond, mask)).all()


def test_gradients_reach_every_parameter():
    new = _net()
    new.train()
    z, t, cond, mask = _inputs()
    new(z, t, cond, mask).square().mean().backward()
    assert all(p.grad is not None for p in new.parameters())


def test_param_names_the_optimizer_matches():
    """configs/model/cloudweaver.yaml's adamw_patterns, and the time embedding."""
    names = {n for n, _ in CurtainUNet(CANVAS, 2, 1, D, block_out_channels=CH).named_parameters()}
    for prefix in ("conv_in.", "conv_out.", "time_embedding.linear_1."):
        assert any(n.startswith(prefix) for n in names), prefix
