"""`nn_fill` (2D distance transform of the column mask + a gather) is the 3D nearest-neighbour
fill of a sweep volume, whose holes are whole columns: identical, ties included."""
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from cloudweaver.evaluate.fills import nn_fill


def _nn_3d(vol, obs):
    _, (iz, iy, ix) = distance_transform_edt(~np.broadcast_to(obs, vol.shape), return_indices=True)
    return vol[iz, iy, ix]


def test_nn_fill_is_the_3d_nearest_neighbour():
    rng = np.random.default_rng(0)
    B, L, H, W = 3, 6, 24, 24
    vol = rng.standard_normal((B, L, H, W)).astype(np.float32)
    obs = rng.random((B, H, W)) < 0.15
    obs[2] = False
    obs[2, 4, 4] = obs[2, 4, 12] = obs[2, 12, 4] = obs[2, 12, 12] = True   # equidistant ties
    vol[~np.broadcast_to(obs[:, None], vol.shape)] = np.nan
    got = nn_fill(torch.from_numpy(vol), torch.from_numpy(obs.astype(np.float32))).numpy()
    for b in range(B):
        np.testing.assert_array_equal(got[b], _nn_3d(vol[b], obs[b]))
