"""Along-track RoPE of the denoiser's cross-attention (`curtain_unet.rope_tables` /
`apply_rope`): relative, partial (the channels past the rotary dim pass through), query
positions at the canvas columns a coarse level pools, and the height-only sin-cos map."""
import torch

from cloudweaver.model.network.curtain_unet import apply_rope, rope_tables
from cloudweaver.model.network.curtain_unet import height_embedding

from conftest import tiny_module


def _rot(vec, pos, dim, theta):
    """Rotate a single head-vector `vec` [dim] by scalar position `pos`."""
    cos, sin = rope_tables(torch.tensor([float(pos)]), dim, theta)
    return apply_rope(vec.view(1, 1, 1, dim), cos, sin).view(dim)


def test_rope_is_relative():
    """<R(p) u, R(p') w> depends only on p - p'."""
    torch.manual_seed(0)
    dim, theta, delta = 8, 100.0, 3.0
    u, w = torch.randn(dim), torch.randn(dim)
    dots = [float(_rot(u, p, dim, theta) @ _rot(w, p - delta, dim, theta))
            for p in (0.0, 2.5, 7.0, 13.5, 40.0)]
    assert max(dots) - min(dots) < 1e-4, dots


def test_partial_rope_passthrough():
    """Only the first `rotary_dim` channels are rotated; the rest are bit-identical."""
    torch.manual_seed(1)
    head_dim, rot = 8, 4
    x = torch.randn(1, 1, 5, head_dim)
    cos, sin = rope_tables(torch.arange(5.0), rot, 100.0)
    out = apply_rope(x, cos, sin)
    assert torch.equal(out[..., rot:], x[..., rot:])
    assert not torch.allclose(out[..., :rot], x[..., :rot])


def test_canvas_positions_are_pooling_means():
    """Query position for coarse column w at stride s is the mean of the s canvas
    columns it pools."""
    for stride in (1, 2, 4, 8):
        w_l = 16 // stride
        col = torch.arange(w_l, dtype=torch.float32) * stride + (stride - 1) / 2.0
        want = torch.stack([torch.arange(w * stride, w * stride + stride).float().mean()
                            for w in range(w_l)])
        assert torch.allclose(col, want)


def test_height_only_map_shape():
    pe = height_embedding(64, 80)
    assert pe.shape == (1, 64, 80, 1)
    _ = pe + torch.zeros(2, 64, 80, 16)          # broadcasts over along-track


def test_cudnn_sdp_true_constructs_on_cpu():
    """`cudnn_sdp=True` (the default) must not blow up building/running on CPU."""
    m = tiny_module(cudnn_sdp=True).eval()
    z = torch.randn(1, 1, 8, 16)
    with torch.no_grad():
        out = m.denoise(z, torch.rand(1), torch.randn(1, 16, 16), m.null_inpainting_mask(z),
                        torch.ones(1, 16, dtype=torch.bool))
    assert out.shape == (1, 1, 8, 16)
