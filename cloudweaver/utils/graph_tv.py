"""TV-L1 inpainting with a graph TV over a 3D neighbourhood (Chambolle-Pock).

    TV_N(x) = sum_k w_k * sum_v |x(v + e_k) - x(v)|

over N = {±e_k}: von Neumann (6), 18 or Moore (26). The weights are Boykov & Kolmogorov's
(ICCV 2003), which make TV_N of a binary field converge to the surface area of its level set:
w_k = V * dPhi_k / (pi * |e_k|), dPhi_k the solid angle of e_k's cell in the spherical Voronoi
diagram of the directions (Danek & Matula, VISAPP 2010, Eq. 14). Isotropic values: von Neumann
2/3; Moore 0.18311 (face), 0.10460 (edge), 0.08128 (corner). `spacing` makes the grid
anisotropic (physical units).

The dual prox is a per-edge clamp to [-lambda_tv, lambda_tv]; the step size uses the operator
norm on the infinite lattice. The rest is `tv_inpaint.tv_l1_inpaint_3d`'s.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch


def half_offsets(name):
    """One representative of each ±e_k pair -> [K, 3] int (axis order: level, row, col)."""
    max_sq = {"von_neumann": 1, "n18": 2, "moore": 3}[name]
    out = []
    for o in itertools.product((-1, 0, 1), repeat=3):
        sq = sum(c * c for c in o)
        first = next((c for c in o if c), 0)
        if 0 < sq <= max_sq and first > 0:
            out.append(o)
    return np.asarray(out, dtype=int)


def voronoi_solid_angles(dirs):
    """Solid angle of each direction's spherical-Voronoi cell (sums to 4 pi); `dirs` holds both ±e_k."""
    from scipy.spatial import SphericalVoronoi

    u = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    return SphericalVoronoi(u, radius=1.0, center=np.zeros(3)).calculate_areas()


def bk_weights(offsets, spacing=(1.0, 1.0, 1.0)):
    """Boykov-Kolmogorov edge weights for half-offsets [K, 3] -> [K]: V * dPhi_k / (pi |e_k|)."""
    sp = np.asarray(spacing, dtype=float)
    phys = offsets * sp
    dphi = voronoi_solid_angles(np.concatenate([phys, -phys]))[:len(offsets)]
    return np.prod(sp) * dphi / (math.pi * np.linalg.norm(phys, axis=1))


def neighbourhood(name, weights="bk", spacing=(1.0, 1.0, 1.0)):
    """(offsets [K, 3], weights [K]) for a named system; weights 'bk' or 'uniform'."""
    off = half_offsets(name)
    if weights == "bk":
        w = bk_weights(off, spacing)
    elif weights == "uniform":
        w = np.ones(len(off))
    else:
        raise ValueError(f"weights must be 'bk' or 'uniform', got {weights!r}")
    return off, w


def op_norm(offsets, weights, n=64):
    """||K|| on the infinite lattice: sqrt(max_w sum_k w_k^2 |e^{i w.e_k} - 1|^2), an upper bound."""
    w1 = np.linspace(-math.pi, math.pi, n + 1)
    om = np.stack(np.meshgrid(w1, w1, w1, indexing="ij"), -1).reshape(-1, 3)
    sym = (4 * weights[None] ** 2 * np.sin(om @ offsets.T / 2) ** 2).sum(1)
    return float(np.sqrt(sym.max()))


def _slices(o, n):
    """(slice for v, slice for v + o) along one axis of length n."""
    return (slice(0, n - o), slice(o, n)) if o >= 0 else (slice(-o, n), slice(0, n + o))


def _pair(off, shape):
    a, b = zip(*(_slices(int(o), n) for o, n in zip(off, shape[-3:])))
    return (Ellipsis, *a), (Ellipsis, *b)


def graph_tv(x, offsets, weights):
    """TV_N(x) summed over the last three axes (leading axes kept)."""
    tot = torch.zeros(x.shape[:-3], dtype=x.dtype, device=x.device)
    for off, w in zip(offsets, weights):
        a, b = _pair(off, x.shape)
        tot += w * (x[b] - x[a]).abs().sum(dim=(-3, -2, -1))
    return tot


def _pad_for(sl, shape):
    """F.pad widths that put a tensor of `sl`'s slice back at its place in `shape[-3:]`."""
    pad = []
    for s, n in zip(reversed(sl[1:]), reversed(shape[-3:])):   # F.pad runs last axis first
        pad += [s.start, n - s.stop]
    return tuple(pad)


def _make_cp_step(offsets, weights, shape):
    """One fused (compilable) Chambolle-Pock iteration of `graph_tv_l1_inpaint_3d` ->
    step(x, x_bar, p, observed, mask, l1_ref) -> (x, x_bar, p).
    """
    pairs = [_pair(o, shape) for o in offsets]
    pads = [(_pad_for(a, shape), _pad_for(b, shape)) for a, b in pairs]
    weights = [float(w) for w in weights]

    def step(x, x_bar, p, observed, mask, sigma: float, tau: float, lambda_tv: float,
             thresh: float, l1_ref):
        p = [(pk + (sigma * w) * (x_bar[b] - x_bar[a])).clamp(-lambda_tv, lambda_tv)
             for pk, (a, b), w in zip(p, pairs, weights)]
        kt = sum(w * (torch.nn.functional.pad(pk, pb) - torch.nn.functional.pad(pk, pa))
                 for pk, (pa, pb), w in zip(p, pads, weights))
        x_new = x - tau * kt
        if thresh > 0:
            d = x_new if l1_ref is None else x_new - l1_ref
            d = torch.sign(d) * torch.clamp(d.abs() - thresh, min=0.0)
            x_new = d if l1_ref is None else d + l1_ref
        x_new = torch.where(mask, observed, x_new)
        return x_new, 2 * x_new - x, p

    return step


_compiled_steps = {}   # (offsets, weights, shape) -> compiled step; one graph per shape


@torch.no_grad()
def graph_tv_l1_inpaint_3d(observed, mask, offsets, weights, lambda_tv=1.0, lambda_l1=0.1,
                           n_iter=2000, tol=1e-5, check_every=25, init=None, verbose=False,
                           history=None, l1_ref=None, compile=False):
    """min_x lambda_tv * TV_N(x) + lambda_l1 * ||x - l1_ref||_1  s.t.  x[mask] == observed[mask]

    observed: (..., A, B, C); leading axes are independent volumes; NaN outside `mask` is safe.
    mask: bool, broadcastable (a [..., 1, H, W] curtain mask covers every level).
    l1_ref: what the l1 term pulls the holes toward (None: 0, clear sky).
    history: optional list; per check `it`, and per volume `rel` (hole-only relative change) and
        `energy`.
    compile: fused `torch.compile`d iterations (fp32 rounding differs).
    Returns (x, iterations); every volume of the batch meets `tol`.
    """
    if lambda_tv <= 0:
        raise ValueError("lambda_tv must be strictly positive.")
    if lambda_l1 < 0:
        raise ValueError("lambda_l1 must be non-negative.")
    mask = torch.broadcast_to(mask.to(device=observed.device, dtype=torch.bool),
                              observed.shape)
    offsets = np.asarray(offsets, dtype=int)
    weights = [float(w) for w in weights]

    if init is not None:
        x = init.clone()
    else:   # per-volume mean of the observed voxels, as the isotropic solver's warm start
        red = tuple(range(-3, 0))
        num = torch.where(mask, observed, 0.0).sum(red, keepdim=True)
        den = mask.sum(red, keepdim=True).clamp(min=1)
        x = (num / den).expand_as(observed).clone()
    x = torch.where(mask, observed, x)

    L = op_norm(offsets, np.asarray(weights))
    tau = sigma = 0.99 / L
    thresh = tau * lambda_l1
    pairs = [_pair(o, observed.shape) for o in offsets]
    p = [torch.zeros_like(observed[b]) for _, b in pairs]   # dual lives on valid edges only
    x_bar = x.clone()
    eps = torch.finfo(observed.dtype).eps
    red = tuple(range(-3, 0))

    step = None
    if compile:
        key = (offsets.tobytes(), tuple(weights), tuple(observed.shape))
        if key not in _compiled_steps:
            _compiled_steps[key] = torch.compile(_make_cp_step(offsets, weights, observed.shape),
                                                 dynamic=False)
        step = _compiled_steps[key]

    for it in range(n_iter):
        x_old = x
        if step is not None:
            x, x_bar, p = step(x, x_bar, p, observed, mask, sigma, tau, lambda_tv, thresh,
                               l1_ref)
        else:
            x, x_bar = _eager_cp_iter(x, x_bar, p, pairs, weights, observed, mask, sigma,
                                      tau, lambda_tv, thresh, l1_ref)

        if (tol is not None or history is not None) and (it + 1) % check_every == 0:
            den = torch.linalg.vector_norm(x_old.masked_fill(mask, 0.0), dim=red)
            rels = torch.linalg.vector_norm(x - x_old, dim=red) / den.clamp(min=eps)
            rel = rels.max().item()
            if history is not None:
                fid = x if l1_ref is None else x - l1_ref
                energy = lambda_tv * graph_tv(x, offsets, weights) + lambda_l1 * fid.abs().sum(red)
                history.append(dict(it=it + 1, rel=rels.cpu(), energy=energy.cpu()))
            if verbose:
                print(f"    it {it + 1:5d}  rel change {rel:.2e}")
            if tol is not None and rel < tol:
                return x, it + 1
    return x, n_iter


def _eager_cp_iter(x, x_bar, p, pairs, weights, observed, mask, sigma, tau, lambda_tv, thresh,
                   l1_ref):
    """The reference iteration: updates the duals `p` in place -> (x, x_bar)."""
    x_old = x
    # dual ascent + clamp (prox of the conjugate of lambda_tv * ||.||_1)
    for pk, (a, b), w in zip(p, pairs, weights):
        pk.add_(x_bar[b] - x_bar[a], alpha=sigma * w).clamp_(-lambda_tv, lambda_tv)
    # primal descent: x - tau * K^T p
    kt = torch.zeros_like(x)
    for pk, (a, b), w in zip(p, pairs, weights):
        kt[a] -= w * pk
        kt[b] += w * pk
    x = x_old - tau * kt
    if thresh > 0:   # prox of thresh * |x - ref|: soft-threshold around the reference
        d = x if l1_ref is None else x - l1_ref
        d = torch.sign(d) * torch.clamp(d.abs() - thresh, min=0.0)
        x = d if l1_ref is None else d + l1_ref
    x = torch.where(mask, observed, x)
    return x, 2 * x - x_old

