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
Also: `tv_l1_l2_3d`, soft (L2) or hard fidelity with the TV26 or the BK graph TV.
"""
from __future__ import annotations

import itertools
import math
from functools import lru_cache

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


# ---- checks -------------------------------------------------------------------------
def check_adjoint(offsets, weights, shape=(5, 6, 7)):
    """Relative error of <K z, q> == <z, K^T q> in float64; ~1e-16 when correct."""
    z = torch.randn(shape, dtype=torch.float64)
    lhs = rhs = 0.0
    kt = torch.zeros_like(z)
    for off, w in zip(offsets, weights):
        a, b = _pair(off, shape)
        q = torch.randn_like(z[b])
        lhs += float((w * (z[b] - z[a]) * q).sum())
        kt[a] -= w * q
        kt[b] += w * q
    rhs = float((z * kt).sum())
    return abs(lhs - rhs) / abs(lhs)


# ── soft fidelity: TV-L1-L2 (u = display value - disp_lo, 0 = clear sky) ──────────────
# A 3D Moore neighborhood: 6 face + 12 edge + 8 corner directions.
# sqrt(3/26) makes ||grad26 u|| = ||grad u|| for an affine field.
_OFFSETS = tuple(
    (dz, dy, dx, math.sqrt(3 / (26 * (dz*dz + dy*dy + dx*dx))))
    for dz in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if (dz, dy, dx) != (0, 0, 0)
)
# ||D_delta|| <= 2, so ||grad26||^2 <= 4 * sum_delta weight_delta^2.
_GRAD_NORM_BOUND = 2 * math.sqrt(sum(w*w for _, _, _, w in _OFFSETS))


@lru_cache(maxsize=None)
def _edges(ndim):
    """Source/destination slices for every valid (non-wrapping) 3D edge."""
    batch = (slice(None),) * (ndim - 3)
    edges = []
    for dz, dy, dx, w in _OFFSETS:
        delta = (dz, dy, dx)
        src = batch + tuple(slice(None, -d) if d > 0 else
                            slice(-d, None) if d < 0 else slice(None)
                            for d in delta)
        dst = batch + tuple(slice(d, None) if d > 0 else
                            slice(None, d) if d < 0 else slice(None)
                            for d in delta)
        edges.append((src, dst, w))
    return tuple(edges)


def gradient_26(u):
    """26 directional finite differences; shape (..., L, H, W, 26)."""
    g = u.new_zeros((*u.shape, 26))
    for j, (src, dst, w) in enumerate(_edges(u.ndim)):
        g[src + (j,)] = w * (u[dst] - u[src])
    return g


def divergence_26(p):
    """Negative adjoint of gradient_26: div26(p) = -grad26.T @ p."""
    d = p.new_zeros(p.shape[:-1])
    for j, (src, dst, w) in enumerate(_edges(d.ndim)):
        q = p[..., j]
        d[src] += w * q[src]
        d[dst] -= w * q[src]
    return d


class _BKDual:
    """Graph-TV dual for `tv="bk"`: one tensor per Moore half-offset, unit spacing."""

    def __init__(self, shape, like):
        off, self.w = neighbourhood("moore", "bk")
        self.pairs = [_pair(o, shape) for o in off]
        self.p = [like.new_zeros(like[b].shape) for _, b in self.pairs]
        self.norm = op_norm(off, self.w)

    def step(self, x_bar, sigma, lambda_tv):
        """Dual ascent + per-edge clamp; returns K^T p (so x - tau * K^T p)."""
        kt = torch.zeros_like(x_bar)
        for k, ((a, b), wk) in enumerate(zip(self.pairs, self.w)):
            self.p[k] = (self.p[k] + sigma * wk * (x_bar[b] - x_bar[a])).clamp(-lambda_tv, lambda_tv)
            kt[b] += wk * self.p[k]
            kt[a] -= wk * self.p[k]
        return kt


@torch.no_grad()
def tv_l1_l2_3d(observed, mask, lambda_tv=1.0, lambda_l1=0.1,
                weight=1.0, n_iter=2000, tol=1e-5, init=None,
                nonneg=False, check_every=25, verbose=False, callback=None,
                tv="iso", l1_weight=None):
    """Chambolle-Pock for TV + L1 with soft (L2) or hard fidelity on the mask:

        lambda_tv * TV(u) + lambda_l1 * sum_v l1_weight(v) |u(v)| + (weight / 2) * sum_mask (u - observed)^2

    observed: (..., L, H, W), NaN outside `mask` ignored; mask: broadcastable bool.
    weight: inf = hard (u = observed on the mask), or a finite tensor >= 0 per observed voxel.
    tv: "iso" (TV26: all 26 Moore differences, 1 / distance weights, voxel units) or "bk" (the BK
        graph TV; the same lambda_tv is ~2.6x weaker than TV26).
    callback(it, x_new, x): every `check_every` iterations.
    Returns (u, iterations).
    """
    if observed.ndim < 3 or not observed.is_floating_point():
        raise ValueError("observed must be a floating tensor with >=3 spatial axes")
    if lambda_tv <= 0 or lambda_l1 < 0:
        raise ValueError("require lambda_tv > 0, lambda_l1 >= 0")
    if torch.is_tensor(weight):
        weight = torch.broadcast_to(weight.to(observed.device, observed.dtype), observed.shape)
        if not (torch.isfinite(weight).all() and (weight >= 0).all()):
            raise ValueError("a per-voxel weight must be finite and >= 0")
    elif weight <= 0:
        raise ValueError("require weight > 0")
    if check_every < 1:
        raise ValueError("check_every must be >= 1")
    if tv not in ("iso", "bk"):
        raise ValueError(f"tv must be 'iso' or 'bk', got {tv!r}")

    mask = torch.broadcast_to(mask.to(observed.device, dtype=torch.bool), observed.shape)
    if l1_weight is not None:
        l1_weight = torch.broadcast_to(torch.as_tensor(l1_weight, device=observed.device,
                                                       dtype=observed.dtype), observed.shape)
        if not (torch.isfinite(l1_weight).all() and (l1_weight >= 0).all()):
            raise ValueError("l1_weight must be finite and >= 0")
    hard = not torch.is_tensor(weight) and math.isinf(weight)
    f = torch.where(mask, observed, 0.0)
    if init is not None:
        if init.shape != observed.shape:
            raise ValueError("init must have the same shape as observed")
        x = torch.where(mask, f, init) if hard else init.clone()
    else:
        mean = f.sum() / mask.sum().clamp(min=1)
        x = torch.where(mask, f, mean)

    x_bar = x.clone()
    if tv == "bk":
        bk = _BKDual(x.shape, x)
        tau = sigma = 0.99 / bk.norm
    else:
        p = x.new_zeros((*x.shape, 26))
        tau = sigma = 0.99 / _GRAD_NORM_BOUND
    # Hard: the prox of the constraint is an overwrite, so the data term leaves the prox.
    data = 0.0 if hard else tau * weight
    denom = 1.0 + data * mask
    threshold = (tau * lambda_l1) / denom
    if l1_weight is not None:
        threshold = threshold * l1_weight

    for it in range(n_iter):
        if tv == "bk":
            # prox of the conjugate of lambda_tv * graph TV: per-edge clamp.
            kt = bk.step(x_bar, sigma, lambda_tv)
        else:
            # prox of the conjugate of lambda_tv * TV26: local L2-ball projection.
            p = p + sigma * gradient_26(x_bar)
            p = p / (torch.linalg.vector_norm(p, dim=-1, keepdim=True)
                     / lambda_tv).clamp(min=1.0)
            # div26 = -grad26.T, so K^T p = -div26(p).
            kt = -divergence_26(p)

        # Exact joint prox of L1 and masked quadratic data fidelity (hard: L1, then overwrite).
        z = (x - tau * kt + data * f) / denom
        if nonneg:
            x_new = (z - threshold).clamp(min=0.0)
        else:
            x_new = z.sign() * (z.abs() - threshold).clamp(min=0.0)
        if hard:
            x_new = torch.where(mask, f, x_new)
        x_bar = 2 * x_new - x

        if callback is not None and (it + 1) % check_every == 0:
            callback(it + 1, x_new, x)
        if tol is not None and (it + 1) % check_every == 0:
            rel =(torch.linalg.vector_norm(x_new - x) /
                   torch.linalg.vector_norm(x).clamp(min=1e-8)).item()
            if verbose:
                print(f"it {it + 1:5d}  relative change {rel:.2e}")
            if rel < tol:
                return x_new, it + 1
        x = x_new

    return x, n_iter
