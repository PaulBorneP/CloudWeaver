"""Along-track inpainting in the flow-matching module.

Covers the training-time context sampler's invariants, the training loss's use of the
mask (clean context in, context columns out of the loss), and the sampler's contract:
the given columns come out exactly as supplied, and every denoiser call — including
Heun's corrector — sees them clean, as in training.
"""
import types

import pytest
import torch

from cloudweaver.model.flow_matching_module import Module

from conftest import tiny_module

D, L, N = 16, 8, 16          # token dim, levels, along-track (the tiny denoiser's canvas)


def _module(inpainting_prob=0.5, method="euler", steps=4):
    return tiny_module(levels=L, width=N, inpainting_prob=inpainting_prob,
                       sampling_method=method, num_sampling_steps=steps).eval()


def _context(bsz=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    known = torch.randn(bsz, 1, L, N, generator=g)
    m = torch.zeros(bsz, 1, 1, N)
    m[..., [1, 4, 5, 11]] = 1.0
    cond = torch.randn(bsz, N, D, generator=g)
    return known, m, cond


# ── training-time context sampler ───────────────────────────────────────────

def test_sample_mask_invariants():
    """No context in the padding, and every sample keeps a column to generate."""
    torch.manual_seed(0)
    stub = types.SimpleNamespace(inpainting_prob=1.0, inp_tau_frac=0.2)
    n, bsz = 64, 4000
    raw_w = torch.randint(1, n + 1, (bsz,))
    m = Module.sample_inpainting_mask(stub, raw_w, n, "cpu", torch.float32)
    assert m.shape == (bsz, 1, 1, n)
    m = m.view(bsz, n)
    assert set(m.unique().tolist()) <= {0.0, 1.0}
    pad = torch.arange(n) >= raw_w.view(-1, 1)
    assert not m[pad].any()
    assert (m.sum(1) <= raw_w - 1).all()
    assert m.sum() > 0                               # prob 1 -> context does get drawn


def test_sample_mask_prob_zero_is_all_zero():
    stub = types.SimpleNamespace(inpainting_prob=0.0, inp_tau_frac=0.2)
    m = Module.sample_inpainting_mask(stub, torch.full((64,), 30), 32, "cpu", torch.float32)
    assert not m.any()


# ── training loss ───────────────────────────────────────────────────────────

def test_loss_feeds_clean_context_and_drops_it_from_the_loss():
    torch.manual_seed(0)
    model = _module(inpainting_prob=1.0).train()
    bsz = 8
    x = torch.randn(bsz, 1, L, N)
    batch = {"target": x, "raw_W": torch.full((bsz,), 13), "channel_names": ["iwc"]}
    seen = {}
    real = model.denoise

    def spy(z, t, cond, m=None, cond_mask=None):
        seen["z"], seen["m"] = z.clone(), m.clone()
        return real(z, t, cond, m, cond_mask)

    model.denoise = spy
    _, valid = model._loss_se(batch, torch.full((bsz,), 0.3), cond=(torch.randn(bsz, N, D), None))
    ctx = seen["m"].view(bsz, N) > 0
    assert ctx.any()
    zc = seen["z"].permute(0, 3, 1, 2)[ctx]           # [n_ctx, C, L]
    assert torch.equal(zc, x.permute(0, 3, 1, 2)[ctx])
    assert not (valid & ctx).any()


# ── sampling ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("method", ["euler", "heun"])
def test_generate_returns_context_exactly(method):
    torch.manual_seed(0)
    model = _module(method=method)
    known, m, cond = _context()
    out = model.generate(cond, None, known=known, known_mask=m)
    ctx = m[0, 0, 0].bool()                           # same column set for every sample
    assert torch.equal(out[..., ctx], known[..., ctx])
    assert not torch.equal(out[..., ~ctx], known[..., ~ctx])


@pytest.mark.parametrize("method", ["euler", "heun"])
def test_every_denoiser_call_sees_clean_context(method):
    """Heun's corrector is a second denoiser call per step; its input must carry the
    clean context just like the predictor's (the state training produces)."""
    torch.manual_seed(0)
    model = _module(method=method)
    known, m, cond = _context()
    ctx = m[0, 0, 0].bool()                           # same column set for every sample
    inputs = []
    real = model.denoise

    def spy(z, t, cond, m=None, cond_mask=None):
        inputs.append(z[..., ctx].clone())
        return real(z, t, cond, m, cond_mask)

    model.denoise = spy
    model.generate(cond, None, known=known, known_mask=m)
    n_calls = model.steps * (2 if method == "heun" else 1) - (1 if method == "heun" else 0)
    assert len(inputs) == n_calls                    # last step is always Euler
    for zc in inputs:
        assert torch.equal(zc, known[..., ctx])


def test_generate_context_guards():
    known, m, cond = _context()
    model = _module()
    with pytest.raises(ValueError, match="together"):
        model.generate(cond, None, known=known)
    with pytest.raises(ValueError, match="together"):
        model.generate(cond, None, known_mask=m)
