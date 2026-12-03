"""Filling a curtain-sweep volume: the voxels no curtain crossed, from the ones it did.

The holes are whole columns. `fill_scenes` fills a batch of scenes (normalized space) with
`nn` (3D nearest neighbour: the method), `tv_iso` / `tv_moore` (TV-L1 with isotropic or graph
TV, `cloudweaver/utils/`), or `bilinear` (per level, on the Delaunay triangulation).
"""
import numpy as np
import torch

from cloudweaver.plotting.style import bounds, from_display, to_display
from cloudweaver.utils import graph_tv as gtv
from cloudweaver.utils.tv_inpaint import tv_l1_inpaint_3d

FILLS = ("nn", "tv_iso", "tv_vonneumann", "tv_moore")
BATCHED_FILLS = ("tv_iso", "tv_moore", "nn", "bilinear")  # fill_scenes'


def nn_inpaint_volume(vol, obs):
    """3D nearest-neighbour fill of a volume's NaN holes -> [L, H, W] float32.

    vol [L, H, W], NaN where unobserved; obs [H, W], True = observed. Values are copied, never
    combined; observed voxels come back unchanged.
    """
    vol = np.asarray(vol, dtype=np.float32)
    if not obs.any():                         # nothing to copy from
        return vol.copy()
    from scipy.ndimage import distance_transform_edt

    _, (iz, iy, ix) = distance_transform_edt(~np.broadcast_to(obs, vol.shape),
                                             return_indices=True)
    return vol[iz, iy, ix]


def fill_label(fill, lambda_l1):
    return "3D NN fill" if fill == "nn" else f"{fill} λ={lambda_l1:g}"


# --------------------------------------------------------------- batches of scenes
def tv_fill(vol, hits, name, args):
    """Batched `inpaint_volume`: [B, L, H, W] normalized, NaN holes -> filled. Chunks of `--tv_batch`
    share one solve (and its stopping test: `--tv_batch 1` is the exact per-scene fill).
    """
    disp_lo, _ = bounds(name)
    out = []
    for lo in range(0, vol.shape[0], args.tv_batch):
        v = to_display(vol[lo:lo + args.tv_batch], name)
        m = (hits[lo:lo + args.tv_batch] > 0)[:, None].expand_as(v)
        u = torch.nan_to_num(v - disp_lo, nan=0.0)
        init = torch.stack([torch.where(mb, ub, ub[mb].mean() if mb.any() else 0.0)
                            for ub, mb in zip(u, m)])
        u_hat, _ = tv_l1_inpaint_3d(u, m, lambda_tv=args.tv_lambda, lambda_l1=args.tv_l1,
                                    n_iter=args.tv_iters, tol=args.tv_tol, check_every=25, init=init,
                                    compile=args.compile)
        out.append(from_display(torch.where(m, v, u_hat + disp_lo), name))
    return torch.cat(out)


def moore_fill(vol, hits, name, args, diag=None):
    """`tv_fill` with the Moore (26-neighbour, BK weights) graph TV.

    `diag`: optional list, per scene the solver's checks `it`, `rel`, `energy`, the chunk's
    `n_iter` and `converged`.
    """
    disp_lo, _ = bounds(name)
    off, w = gtv.neighbourhood("moore")
    out = []
    for lo in range(0, vol.shape[0], args.tv_batch):
        v = to_display(vol[lo:lo + args.tv_batch], name)
        m = (hits[lo:lo + args.tv_batch] > 0)[:, None].expand_as(v)
        u = torch.nan_to_num(v - disp_lo, nan=0.0)
        init = torch.stack([torch.where(mb, ub, ub[mb].mean() if mb.any() else 0.0)
                            for ub, mb in zip(u, m)])
        hist = [] if diag is not None else None
        u_hat, n_run = gtv.graph_tv_l1_inpaint_3d(u, m, off, w, lambda_tv=args.tv_lambda,
                                                  lambda_l1=args.tv_l1, n_iter=args.tv_iters,
                                                  tol=args.tv_tol, check_every=25, init=init,
                                                  compile=args.compile, history=hist)
        if hist:
            its = torch.tensor([h["it"] for h in hist])
            rel = torch.stack([h["rel"] for h in hist], 1)          # [chunk, K]
            energy = torch.stack([h["energy"] for h in hist], 1)
            diag += [dict(it=its, rel=r, energy=e, n_iter=n_run, converged=bool(r[-1] < args.tv_tol))
                     for r, e in zip(rel, energy)]
        out.append(from_display(torch.where(m, v, u_hat + disp_lo), name))
    return torch.cat(out)


def nn_fill(vol, hits):
    """Batched 3D nearest-neighbour fill: a 2D distance transform of the column mask plus a gather
    (the holes are whole columns, so this equals the 3D fill up to ties).
    """
    from scipy.ndimage import distance_transform_edt
    obs = (hits > 0).cpu().numpy()
    out = vol.clone()
    for b in range(len(vol)):
        if not obs[b].any():                          # nothing to copy from
            continue
        _, (iy, ix) = distance_transform_edt(~obs[b], return_indices=True)
        iy = torch.as_tensor(iy, device=vol.device)
        ix = torch.as_tensor(ix, device=vol.device)
        out[b] = vol[b][:, iy, ix]
    return out


def bilinear_fill(vol, hits):
    """Piecewise-linear fill per level on the Delaunay triangulation of the observed columns.
    Outside their hull, or with fewer than 3 non-collinear columns: nearest neighbour.
    """
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import QhullError

    out = nn_fill(vol, hits)
    obs = (hits > 0).cpu().numpy()
    for b in range(len(vol)):
        known, holes = np.argwhere(obs[b]), np.argwhere(~obs[b])
        if len(known) < 3 or len(holes) == 0:
            continue
        values = vol[b][:, known[:, 0], known[:, 1]].T.cpu().numpy()      # [columns, L]
        try:
            filled = LinearNDInterpolator(known, values)(holes)           # [holes, L]
        except QhullError:                                                # collinear columns
            continue
        inside = np.isfinite(filled).all(1)
        ys = torch.as_tensor(holes[inside, 0], device=vol.device)
        xs = torch.as_tensor(holes[inside, 1], device=vol.device)
        out[b][:, ys, xs] = torch.as_tensor(filled[inside].T, dtype=vol.dtype, device=vol.device)
    return out


def fill_scenes(method, vol, hits, name, args, diag=None):
    """[B, L, H, W] normalized, NaN holes -> filled. `diag`: `moore_fill`'s record (tv_moore only)."""
    if method == "tv_iso":
        return tv_fill(vol, hits, name, args)
    if method == "tv_moore":
        return moore_fill(vol, hits, name, args, diag)
    if method == "nn":
        return nn_fill(vol, hits)
    if method == "bilinear":
        return bilinear_fill(vol, hits)
    raise ValueError(f"unknown fill {method!r}; valid: {BATCHED_FILLS}")
