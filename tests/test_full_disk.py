"""The full-disk format and tiling (`cloudweaver/data/full_disk.py`) and the overlap-as-context sweep.

Two of these read the local FDL data (skipped without it): they are the evidence that a full-disk
tile carries the time and angle channels the model trained on. The rest is geometry and the
`state=` path of `CurtainProbe.sweep_sequential_batched`, on the tiny CPU module of
`test_sequential_batched.py`.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.ndimage import distance_transform_edt

pytest.importorskip("pyproj", reason="the full-disk geometry needs `uv sync --extra fulldisk`")

from cloudweaver.data.constants import BAND_MAPPING
from cloudweaver.data.full_disk import (TILE, angle_bands, dataset_coverage, fdl_date, scan_end_time,
                                tile_grid, tile_sample, tile_waves)
from cloudweaver.evaluate.fm_full_disk import plan
from cloudweaver.model.curtain_probe import CurtainProbe

from test_sequential_batched import D, G, L, _module

FDL = Path(__file__).resolve().parents[1] / "DATA" / "FDL" / "finetune" / "msg"
PARQUET = FDL / "METADATA" / "collection.parquet"
needs_fdl = pytest.mark.skipif(not PARQUET.exists(), reason="no local FDL data")


# ---- the format -----------------------------------------------------------------------------
def test_tile_sample_reorders_bands_like_fdl_dataset():
    """Band i of the full-disk tif holds i: the sample's channels come out in BAND_MAPPING order
    (the order FDLDataset reads a geo_patch.tif in), the overpass mask last."""
    bands = np.arange(16, dtype=np.float32)[:, None, None] * np.ones((16, 4, 4), np.float32)
    s = tile_sample(bands, "2018-11-30 11:42:42")
    assert s["image"].shape == (15, 4, 4)
    assert s["image"][:, 0, 0].tolist() == BAND_MAPPING[:-1]
    assert s["overpass_mask"][0, 0] == BAND_MAPPING[-1]


@needs_fdl
def test_fdl_date_reproduces_stac_time_start():
    df = pd.read_parquet(PARQUET, columns=["cloud3d:geostationary_id", "stac:time_start"])
    ours = df["cloud3d:geostationary_id"].map(lambda pid: fdl_date(scan_end_time(pid)))
    theirs = df["stac:time_start"].map(str)
    assert (ours == theirs).all(), f"{int((ours != theirs).sum())} rows differ"


@needs_fdl
@pytest.mark.parametrize("sample_id", [0, 1, 5000, 90000])     # MSG4, MSG3, MSG2, MSG4 (winter)
def test_angle_bands_reproduce_fdl_tiles(sample_id):
    rasterio = pytest.importorskip("rasterio")
    from pyproj import CRS, Transformer
    tif = FDL / "DATA" / str(sample_id) / "geo_patch.tif"
    if not tif.exists():
        pytest.skip(f"no {tif}")
    df = pd.read_parquet(PARQUET, columns=["internal:current_id", "cloud3d:geostationary_id"])
    pid = df.loc[df["internal:current_id"] == sample_id, "cloud3d:geostationary_id"].item()
    with rasterio.open(tif) as ds:
        stored, T, crs = ds.read(list(range(12, 16))).astype(np.float64), ds.transform, ds.crs
    jj, ii = np.meshgrid(np.arange(TILE) + 0.5, np.arange(TILE) + 0.5)
    x, y = T * (jj, ii)
    lon, lat = Transformer.from_crs(CRS.from_wkt(crs.to_wkt()), CRS.from_epsg(4326),
                                    always_xy=True).transform(x, y)
    ours = angle_bands(lat, lon, scan_end_time(pid))
    assert np.abs(ours - stored).max() < 1e-2      # degrees; the scan start time is off by ~2.7


# ---- tiling ---------------------------------------------------------------------------------
def test_stride_192_tiles_the_disk_exactly():
    tiles = tile_grid(np.ones((3712, 3712), bool), 192)
    assert len(tiles) == 19 * 19
    assert max(t[2] for t in tiles) + TILE == 3712 and max(t[3] for t in tiles) + TILE == 3712


def test_tile_grid_keeps_only_fully_valid_tiles():
    valid = np.ones((1000, 1000), bool)
    valid[600, 300] = False
    tiles = tile_grid(valid, 128)
    assert tiles and all(valid[r:r + TILE, c:c + TILE].all() for _, _, r, c in tiles)
    assert not any(r <= 600 < r + TILE and c <= 300 < c + TILE for _, _, r, c in tiles)


class _Disk:
    """Just what `plan` reads of a rasterio dataset: every band finite, satellite zenith 0."""
    height = width = 1400

    def read(self, band=None):
        return np.zeros((self.height, self.width), np.float32) if band else \
            np.zeros((1, self.height, self.width), np.float32)


@pytest.mark.parametrize("stride", [128, 160, 192])
def test_refine_tiles_put_every_first_pass_seam_inside_a_tile(stride):
    """--refine: the grid shifted by stride / 2, inside the canvas, each old interior tile edge
    >= stride / 2 px from the border of some shifted tile (so the seam is decided in its middle)."""
    args = SimpleNamespace(whole_disk=False, max_satz=70.0, bbox=None, stride=stride, refine=True)
    (r0, r1, c0, c1), tiles, refine = plan(args, _Disk())
    assert refine and not ({t[2:] for t in tiles} & {t[2:] for t in refine})
    assert all(r0 <= r and r + TILE <= r1 and c0 <= c and c + TILE <= c1 for _, _, r, c in refine)
    half = stride // 2
    for axis, lo, hi in ((2, r0, r1), (3, c0, c1)):
        starts = sorted({t[axis] for t in refine})
        for e in {t[axis] + k * TILE for t in tiles for k in (0, 1)}:
            if lo < e < hi:
                assert any(s + half <= e <= s + TILE - half for s in starts), (axis, e)
    args.refine = False
    assert plan(args, _Disk())[2] == []


@pytest.mark.parametrize("stride", [128, 160, 192, 255])
def test_waves_see_the_raster_sweeps_painted_state(stride):
    """Same-wave tiles never overlap; every overlapping earlier tile is in an earlier wave."""
    rng = np.random.default_rng(stride)
    tiles = [t for t in tile_grid(np.ones((2000, 2000), bool), stride) if rng.random() > 0.2]
    wave_of = {t: k for k, wave in enumerate(tile_waves(tiles, stride)) for t in wave}
    assert set(wave_of) == set(tiles)

    def overlap(a, b):
        return abs(a[2] - b[2]) < TILE and abs(a[3] - b[3]) < TILE

    for i, a in enumerate(tiles):                       # tiles are in raster order
        for b in tiles[i + 1:]:
            if overlap(a, b):
                assert wave_of[a] < wave_of[b], (a, b)


def test_dataset_coverage_counts_tile_footprints():
    from rasterio.transform import Affine
    T = Affine(3000.0, 0, -1500.0 * 1000, 0, -3000.0, 1500.0 * 1000)    # a 1000 x 1000 grid
    gt = lambda row, col: [T.c + col * T.a, T.a, 0, T.f + row * T.e, 0, T.e]
    # two overlapping tiles, one half off the right edge, one shifted half a pixel (MSG1-3)
    cov = dataset_coverage([gt(10, 20), gt(100, 120), gt(500, 900), gt(700.5, 0.5)], T,
                           (1000, 1000))
    ref = np.zeros((1000, 1000), np.int32)
    for r, c in ((10, 20), (100, 120), (500, 900), (700, 0)):
        ref[r:r + TILE, c:c + TILE] += 1
    np.testing.assert_array_equal(cov, ref)


def test_partial_tiles_keep_anything_touching_a_valid_pixel():
    valid = np.zeros((1000, 1000), bool)
    valid[300:700, 300:700] = True
    full, part = tile_grid(valid, 192), tile_grid(valid, 192, partial=True)
    assert set(full) < set(part)
    assert all(valid[r:r + TILE, c:c + TILE].any() for _, _, r, c in part)
    lost = [t for t in tile_grid(np.ones_like(valid), 192) if t not in part]
    assert lost and not any(valid[r:r + TILE, c:c + TILE].any() for _, _, r, c in lost)


def test_waves_refuse_a_stride_below_half_a_tile():
    with pytest.raises(ValueError):
        tile_waves(tile_grid(np.ones((600, 600), bool), 100), 100)


# ---- curtains and the state= sweep -------------------------------------------------------------
def test_emptiest_first_track_aims_at_the_unpainted_part():
    painted = np.zeros((64, 64), bool)
    painted[:, :40] = True                              # an overlap band on the left
    probe = CurtainProbe(n_curtains=1, curtain_sampler="emptiest", seed=3)
    (ys, xs), = probe.random_tracks(64, 64, painted)
    gap = distance_transform_edt(~painted)
    assert gap[ys, xs].max() == gap.max()               # through the middle of the empty part
    # and painted=None (or nothing painted) is the old draw, so existing seeds still reproduce
    probe.n_curtains = 5
    a = probe.random_tracks(64, 64)
    b = probe.random_tracks(64, 64, np.zeros((64, 64), bool))
    assert all(np.array_equal(p, q) for ca, cb in zip(a, b) for p, q in zip(ca, cb))


def _batch(B):
    return {"image": torch.randn(B, D, G, G), "overpass_mask": torch.zeros(B, G, G)}


def test_empty_state_is_the_stateless_sweep():
    torch.manual_seed(0)
    model, batch, seeds = _module(), _batch(2), [5, 6]
    probe = CurtainProbe(n_curtains=5, gen_batch=2, channel="iwc")
    c0, cols0, n0 = probe.sweep_sequential_batched(model, batch, seeds)
    state = {"acc": torch.zeros(2, G, G, 1, L), "hits": torch.zeros(2, G, G)}
    c1, cols1, n1 = probe.sweep_sequential_batched(model, batch, seeds, state=state)
    torch.testing.assert_close(c0, c1, rtol=0, atol=0)
    assert torch.equal(n0, n1)
    assert state["hits"].sum() > 0                      # updated in place


def test_handed_over_features_are_the_backbones():
    """`cond_feat` replaces the backbone run: its own output changes nothing, others do."""
    torch.manual_seed(0)
    model, batch, seeds = _module(), _batch(2), [5, 6]
    probe = CurtainProbe(n_curtains=5, gen_batch=2, channel="iwc")
    c0, _, _ = probe.sweep_sequential_batched(model, batch, seeds)
    with torch.no_grad():
        feat = model.conditioner.features(model.cond_input(batch))
    c1, _, _ = probe.sweep_sequential_batched(model, batch, seeds, cond_feat=feat)
    torch.testing.assert_close(c0, c1, rtol=0, atol=0)
    c2, _, _ = probe.sweep_sequential_batched(model, batch, seeds, cond_feat=feat.flip(-1))
    assert not torch.equal(c0, c2)


def test_prepainted_pixels_are_context_and_survive():
    """A tile's overlap: handed to every curtain crossing it, and back unchanged at the end."""
    torch.manual_seed(0)
    model, batch = _module(), _batch(1)
    painted = torch.zeros(G, G, dtype=torch.bool)
    painted[:, :3] = True
    value = torch.rand(G, G, 1, L) * 2 - 1              # normalized space
    state = {"acc": torch.where(painted[..., None, None], value, 0.0)[None].clone(),
             "hits": painted.float()[None].clone()}
    probe = CurtainProbe(n_curtains=6, gen_batch=1, channel="iwc")
    _, cols, n_ctx = probe.sweep_sequential_batched(model, batch, [7], state=state)

    crossed = [int(painted[ys, xs].sum()) for ys, xs in cols[0]]
    assert sum(crossed) > 0, "no curtain crossed the overlap -- test is vacuous"
    assert int(n_ctx[0, 0]) == crossed[0]               # first curtain: only the overlap is painted
    assert all(int(n_ctx[s, 0]) >= c for s, c in enumerate(crossed))
    vol = state["acc"][0] / state["hits"][0].clamp(min=1)[..., None, None]
    torch.testing.assert_close(vol[painted], value[painted], rtol=0, atol=1e-5)
