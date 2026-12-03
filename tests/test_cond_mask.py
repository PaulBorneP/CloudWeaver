"""The cross-attention key-padding mask for the conditioning token sequence.

`Conditioner.select_tokens` zero-pads each sample's overpass tokens out to
`mask_token_len`, and those zero tokens are *not* self-ignoring: with no bias on
the key / value projections, a padding token scores a finite logit of
exactly 0, eats `exp(0)` of the softmax mass and contributes a zero value vector. So the
mask has to be handed to the denoiser explicitly. The load-bearing test here is
`test_padding_cannot_reach_output`: it proves the mask is actually *applied* rather than
accepted and dropped, which is the whole class of bug this machinery exists to prevent.
"""
import torch

from conftest import identity_conditioner as _conditioner
from conftest import tiny_module


def _mask_with_counts(counts, grid):
    """Overpass mask [B, grid, grid] whose sample b has `counts[b]` on-pixels,
    laid out row-major from the top-left."""
    m = torch.zeros(len(counts), grid * grid)
    for b, n in enumerate(counts):
        m[b, :n] = 1.0
    return m.view(len(counts), grid, grid)


# ── the key mask itself ──────────────────────────────────────────────────────

def test_key_mask_counts_and_is_a_prefix():
    """`key_mask` must sum to min(n_overpass_pixels, mask_token_len) per sample and be
    a True-block followed by a False-block — `_select_pad` packs the real tokens into
    the front of the row, so anything but a prefix would mislabel them."""
    torch.manual_seed(0)
    grid, L = 6, 12
    c = _conditioner(grid=grid, mask_token_len=L)
    counts = [0, 1, 5, L, L + 7]                       # incl. empty and over-full rows
    mask = _mask_with_counts(counts, grid)
    img = torch.randn(len(counts), c.embed_dim, grid, grid)

    tokens, key_mask = c(img, mask)

    assert tokens.shape == (len(counts), L, c.embed_dim)
    assert key_mask.shape == (len(counts), L)
    assert key_mask.dtype == torch.bool
    for b, n in enumerate(counts):
        assert int(key_mask[b].sum()) == min(n, L)
        # prefix: every True precedes every False
        row = key_mask[b].tolist()
        assert row == sorted(row, reverse=True)
    # the padded tail carries no token content either (pos-emb included)
    assert torch.allclose(tokens[~key_mask], torch.zeros(()))


def test_key_mask_all_true_when_sequence_is_full():
    """raw_W == mask_token_len leaves no padding, so the mask must be a no-op."""
    grid, L = 4, 16                                    # grid*grid == L
    c = _conditioner(grid=grid, mask_token_len=L)
    mask = torch.ones(1, grid, grid)
    tokens, key_mask = c(torch.randn(1, c.embed_dim, grid, grid), mask)

    assert bool(key_mask.all())
    assert (tokens != 0).any()


def test_forward_matches_select_tokens_on_the_sweep_path():
    """`plotting_3d` runs the backbone once and re-selects tokens per swept mask; that
    shortcut must reproduce `forward` exactly, mask included (a hand-inlined copy once
    dropped the 1D pos-emb silently)."""
    torch.manual_seed(1)
    grid, L = 6, 12
    c = _conditioner(grid=grid, mask_token_len=L).eval()
    mask = _mask_with_counts([3, 9], grid)
    img = torch.randn(2, c.embed_dim, grid, grid)

    with torch.no_grad():
        tok_fwd, km_fwd = c(img, mask)
        feat = c.backbone(img).flatten(2).transpose(1, 2)
        tok_sel, km_sel = c.select_tokens(feat, mask)

    assert torch.allclose(tok_fwd, tok_sel, atol=1e-6)
    assert torch.equal(km_fwd, km_sel)


# ── the mask is honoured by the denoiser ─────────────────────────────────────

def _padded(seed, d=16, n_real=6, K=16):
    """Tokens [1, K, d] with `n_real` real ones, the rest padding filled with zeros and with
    noise, and their key mask."""
    torch.manual_seed(seed)
    real = torch.randn(1, n_real, d)
    pad_zero = torch.cat((real, torch.zeros(1, K - n_real, d)), dim=1)
    pad_noise = torch.cat((real, 3 * torch.randn(1, K - n_real, d)), dim=1)
    key_mask = torch.zeros(1, K, dtype=torch.bool)
    key_mask[:, :n_real] = True
    return pad_zero, pad_noise, key_mask


def test_module_denoise_applies_the_mask():
    """`Module.denoise` must hand `cond_mask` to every cross-attention: with it, the
    output differs from attending to every token (`cond_mask=None`)."""
    module = tiny_module().eval()
    pad_zero, _, key_mask = _padded(3)
    z, t = torch.randn(1, 1, 8, 16), torch.rand(1)
    m = module.null_inpainting_mask(z)
    with torch.no_grad():
        on = module.denoise(z, t, pad_zero, m, key_mask)
        off = module.denoise(z, t, pad_zero, m, None)
    assert not torch.allclose(on, off, atol=1e-5)


def test_padding_cannot_reach_output():
    """Whatever sits in the padding slots must not reach `Module.denoise`'s output. The padding is filled with noise rather than zeros so a leak shows in the
    values, not only the softmax mass; unmasked, it does leak (the test is not vacuous)."""
    module = tiny_module().eval()
    pad_zero, pad_noise, key_mask = _padded(6)
    z, t = torch.randn(1, 1, 8, 16), torch.rand(1)
    m = module.null_inpainting_mask(z)
    with torch.no_grad():
        masked = [module.denoise(z, t, c, m, key_mask) for c in (pad_zero, pad_noise)]
        unmasked = [module.denoise(z, t, c, m, None) for c in (pad_zero, pad_noise)]
    torch.testing.assert_close(masked[0], masked[1], atol=1e-5, rtol=0)
    assert not torch.allclose(unmasked[0], unmasked[1], atol=1e-5)
