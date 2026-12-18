"""TV-L1 inpainting of a 3D volume (Chambolle-Pock):

    min_x  lambda_tv * TV_iso(x) + lambda_l1 * ||x||_1   s.t.  x[mask] == observed[mask]

TV_iso(x) = sum sqrt(Dz^2 + Dy^2 + Dx^2) over forward differences. The holes a curtain sweep
leaves are whole columns, so the fill borrows vertical structure from the neighbours. It works
in display space (log10 IWC) shifted so that 0 is clear sky, the value the l1 term pulls toward.
The TV is isotropic in index space (a level, 240 m, weighs like a pixel, ~3 km).
"""
from __future__ import annotations

import math

import numpy as np
import torch

# operators act on the last three axes: level, row, column


def gradient_3d(z):
    """Forward differences along the last three axes -> (..., 3); zero on the last slice."""
    g = torch.zeros((*z.shape, 3), dtype=z.dtype, device=z.device)
    g[..., :-1, :, :, 0] = z[..., 1:, :, :] - z[..., :-1, :, :]
    g[..., :, :-1, :, 1] = z[..., :, 1:, :] - z[..., :, :-1, :]
    g[..., :, :, :-1, 2] = z[..., :, :, 1:] - z[..., :, :, :-1]
    return g


def divergence_3d(q):
    """-grad^T, so the primal step x - tau grad^T p is x + tau div p (`check_adjoint` guards the sign)."""
    div = torch.zeros_like(q[..., 0])

    q0 = q[..., 0]
    div[..., :-1, :, :] += q0[..., :-1, :, :]
    div[..., 1:, :, :] -= q0[..., :-1, :, :]

    q1 = q[..., 1]
    div[..., :, :-1, :] += q1[..., :, :-1, :]
    div[..., :, 1:, :] -= q1[..., :, :-1, :]

    q2 = q[..., 2]
    div[..., :, :, :-1] += q2[..., :, :, :-1]
    div[..., :, :, 1:] -= q2[..., :, :, :-1]

    return div


def soft_threshold(z, threshold):
    """Proximal operator of threshold * ||.||_1."""
    return torch.sign(z) * torch.clamp(torch.abs(z) - threshold, min=0.0)


def _cp_step(x, x_bar, p, observed, mask, sigma: float, tau: float, theta: float,
             lambda_tv: float, thresh: float, nonneg: bool):
    """One fused (compilable) Chambolle-Pock iteration of `tv_l1_inpaint_3d` -> (x, x_bar, p)."""
    # dual: prox of the conjugate of lambda_tv * ||grad(.)||_{2,1}
    # (projection of each 3-vector onto the l2 ball of radius lambda_tv)
    p = p + sigma * gradient_3d(x_bar)
    p = p / torch.clamp(torch.linalg.vector_norm(p, ord=2, dim=-1, keepdim=True) / lambda_tv,
                        min=1.0)

    # primal: x - tau * grad^T(p) == x + tau * div(p)
    x_new = x + tau * divergence_3d(p)
    if thresh > 0:
        x_new = soft_threshold(x_new, thresh)
    if nonneg:
        x_new = torch.clamp(x_new, min=0.0)
    x_new = torch.where(mask, observed, x_new)     # hard equality constraint

    return x_new, x_new + theta * (x_new - x), p   # extrapolation


_cp_step_compiled = None


@torch.no_grad()
def tv_l1_inpaint_3d(observed, mask, lambda_tv=1.0, lambda_l1=0.01, n_iter=1000,
                     tol=1e-5, check_every=25, init=None, warm_start=True,
                     nonneg=False, verbose=False, history=None, snapshot_at=None,
                     on_snapshot=None, compile=False):
    """min_x lambda_tv * TV_iso(x) + lambda_l1 * ||x||_1  s.t.  x[mask] == observed[mask]

    observed: (..., A, B, C); NaN outside `mask` is safe. mask: bool, broadcastable ([H, W] covers
        every level).
    nonneg: project onto x >= 0 (exact after the l1 prox).
    history: optional list, one dict per check (iteration, relative step, objective, distance).
    snapshot_at / on_snapshot: call `on_snapshot(k, x)` at those iterations (0 = the start).
    compile: fused `torch.compile`d iterations (fp32 rounding differs by ~1e-7).

    Stops when the relative change over the holes only is below `tol`. Returns (x, iterations);
    x[mask] == observed[mask] exactly.
    """
    if observed.ndim < 3:
        raise ValueError("observed must have at least three spatial dimensions.")
    if not observed.is_floating_point():
        raise ValueError("observed must be a floating-point tensor.")
    if lambda_tv <= 0:
        raise ValueError("lambda_tv must be strictly positive; projecting the dual onto "
                         "a ball of radius 0 makes the TV term vacuous.")
    if lambda_l1 < 0:
        raise ValueError("lambda_l1 must be non-negative.")
    if check_every < 1:
        raise ValueError("check_every must be at least 1.")

    mask = mask.to(device=observed.device, dtype=torch.bool)
    mask = torch.broadcast_to(mask, observed.shape)

    if init is not None:
        if init.shape != observed.shape:
            raise ValueError("init must have the same shape as observed.")
        x = init.clone()
    elif warm_start and bool(mask.any()):
        x = torch.full_like(observed, observed[mask].mean())
    else:
        x = torch.zeros_like(observed)
    x = torch.where(mask, observed, x)
    x_init = x.clone() if history is not None else None

    p = torch.zeros((*observed.shape, 3), dtype=observed.dtype, device=observed.device)

    # ||grad||^2 <= 12 for 3D forward differences; CP needs tau * sigma * ||grad||^2 < 1.
    step = 0.99 / math.sqrt(12.0)
    tau = sigma = step
    theta = 1.0

    x_bar = x.clone()
    eps = torch.finfo(observed.dtype).eps
    thresh = tau * lambda_l1

    global _cp_step_compiled
    if compile and _cp_step_compiled is None:
        _cp_step_compiled = torch.compile(_cp_step, dynamic=False)
    step_fn = _cp_step_compiled if compile else _cp_step

    if snapshot_at is not None and 0 in snapshot_at:
        on_snapshot(0, x)

    for it in range(n_iter):
        x_old = x                       # x is rebound, never mutated -- no clone needed
        x, x_bar, p = step_fn(x, x_bar, p, observed, mask, sigma, tau, theta, lambda_tv,
                              thresh, nonneg)

        if snapshot_at is not None and (it + 1) in snapshot_at:
            on_snapshot(it + 1, x)

        if (tol is not None or history is not None) and (it + 1) % check_every == 0:
            # hole-only numerator and denominator (observed voxels never change)
            den = torch.linalg.vector_norm(x_old.masked_fill(mask, 0.0))
            rel = (torch.linalg.vector_norm(x - x_old)
                   / torch.clamp(den, min=eps)).item()
            if history is not None:
                g = gradient_3d(x)
                obj = (lambda_tv * torch.linalg.vector_norm(g, ord=2, dim=-1).sum()
                       + lambda_l1 * x.abs().sum()).item()
                d_init = torch.linalg.vector_norm(
                    (x - x_init).masked_fill(mask, 0.0)).item()
                history.append(dict(it=it + 1, rel=rel, obj=obj, d_init=d_init))
            if verbose:
                print(f"    it {it + 1:5d}  rel change {rel:.2e}")
            if tol is not None and rel < tol:
                return x, it + 1

    return x, n_iter


def inpaint_volume(vol, obs, disp_lo, lambda_tv=1.0, lambda_l1=0.1, n_iter=2000,
                   tol=1e-5, nonneg=False, floor=None, device=None, verbose=False):
    """TV-L1 fill of the NaN holes of a display-space volume [L, H, W] -> float32, all finite.

    obs [H, W]: True = observed. The solve runs on vol - disp_lo (0 = clear sky); observed voxels
    are restored bit-exactly. nonneg / floor are off: generated clear sky scatters around disp_lo,
    13 % of voxels below it.
    """
    dev = torch.device(device) if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    v = torch.as_tensor(np.ascontiguousarray(vol), dtype=torch.float32, device=dev)
    m = torch.as_tensor(np.ascontiguousarray(obs), dtype=torch.bool, device=dev)

    # NaN outside the mask is never read; zeroed anyway
    u = torch.nan_to_num(v - disp_lo, nan=0.0)

    u_hat, iters = tv_l1_inpaint_3d(u, m, lambda_tv=lambda_tv, lambda_l1=lambda_l1,
                                    n_iter=n_iter, tol=tol, check_every=25,
                                    nonneg=nonneg, verbose=verbose)

    filled = u_hat + disp_lo
    m3 = m.expand_as(filled)
    if floor is not None:
        # holes only: observed voxels may sit below disp_lo
        filled = torch.where(m3, filled, filled.clamp(min=floor))
    # restore the data exactly: (v - disp_lo) + disp_lo is not bit-exact in float32
    filled = torch.where(m3, v, filled)
    assert torch.equal(filled[m3], v[m3]), "observed voxels moved -- constraint violated"
    return filled.cpu().numpy(), iters


# ---- the two things the step size and the sign depend on ---------------------------
def check_adjoint(shape=(5, 6, 7), device="cpu", dtype=torch.float64):
    """Relative error in <grad z, q> == -<z, div q>. ~1e-16 in float64 when correct."""
    z = torch.randn(shape, device=device, dtype=dtype)
    q = torch.randn((*shape, 3), device=device, dtype=dtype)
    lhs = (gradient_3d(z) * q).sum()
    rhs = -(z * divergence_3d(q)).sum()
    return ((lhs - rhs).abs() / lhs.abs().clamp(min=1e-300)).item()


def grad_op_norm(shape=(20, 24, 28), iters=200):
    """||grad|| by power iteration on grad^T grad == -div(grad(.)). Must be < sqrt(12)."""
    v = torch.randn(shape, dtype=torch.float64)
    v /= v.norm()
    for _ in range(iters):
        v = -divergence_3d(gradient_3d(v))
        n = v.norm()
        v /= n
    return n.sqrt().item()


def self_check(verbose=True):
    """Assert the adjoint identity and the operator-norm bound the step size relies on."""
    adj = check_adjoint()
    nrm = grad_op_norm()
    assert adj < 1e-12, f"divergence is not -grad^T (rel err {adj:.2e}) -- the sign is wrong"
    assert nrm <= math.sqrt(12.0) + 1e-9, f"||grad|| = {nrm} exceeds the sqrt(12) bound"
    if verbose:
        print(f"adjoint  <grad z, q> == -<z, div q>   rel err {adj:.2e}   OK")
        print(f"||grad|| {nrm:.4f}  <  sqrt(12) = {math.sqrt(12.0):.4f}   "
              f"-> tau*sigma*||grad||^2 = {0.99 ** 2 * nrm ** 2 / 12:.4f} < 1   OK")
    return adj, nrm


if __name__ == "__main__":
    self_check()
