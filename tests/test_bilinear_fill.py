"""`bilinear_fill`: exact on a linear field, observed columns kept, finite outside the hull."""
import pytest
import torch

from cloudweaver.evaluate.fills import BATCHED_FILLS, bilinear_fill, fill_scenes, nn_fill


def field(L=4, H=32, W=32):
    """[1, L, H, W], linear in y and x with a per-level offset."""
    y, x = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
    return torch.stack([0.01 * y - 0.02 * x + k for k in range(L)])[None]


def holes_where(truth, hits):
    return truth.masked_fill(~(hits[:, None] > 0), float("nan"))


def test_exact_on_a_linear_field_inside_the_hull():
    truth = field()
    hits = torch.zeros(1, 32, 32)
    hits[0, ::5, ::5] = 1                       # a grid: its hull covers rows / columns 0..30
    out = bilinear_fill(holes_where(truth, hits), hits)
    assert torch.isclose(out[..., :31, :31], truth[..., :31, :31], atol=1e-4).all()


def test_observed_kept_and_outside_the_hull_is_nearest_neighbour():
    truth = field()
    hits = torch.zeros(1, 32, 32)
    hits[0, 10:20, 10:20] = 1
    vol = holes_where(truth, hits)
    out = bilinear_fill(vol, hits)
    assert out.isfinite().all()
    assert torch.equal(out[..., 10:20, 10:20], truth[..., 10:20, 10:20])
    assert torch.equal(out[..., 0, 0], nn_fill(vol, hits)[..., 0, 0])


@pytest.mark.parametrize("cols", [[(3, 3)], [(3, 3), (4, 4)], [(5, 1), (5, 9), (5, 20), (5, 30)]])
def test_columns_that_cannot_be_triangulated_fall_back_to_nearest_neighbour(cols):
    truth = field()
    hits = torch.zeros(1, 32, 32)
    for y, x in cols:
        hits[0, y, x] = 1
    vol = holes_where(truth, hits)
    assert torch.equal(bilinear_fill(vol, hits), nn_fill(vol, hits))


def test_no_observed_column_stays_a_hole():
    vol = torch.full((1, 4, 8, 8), float("nan"))
    assert bilinear_fill(vol, torch.zeros(1, 8, 8)).isnan().all()


def test_reachable_from_fill_scenes():
    assert "bilinear" in BATCHED_FILLS
    truth = field()
    hits = torch.zeros(1, 32, 32)
    hits[0, ::5, ::5] = 1
    vol = holes_where(truth, hits)
    assert torch.equal(fill_scenes("bilinear", vol, hits, "iwc", None), bilinear_fill(vol, hits))
