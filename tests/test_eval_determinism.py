"""Val/test seed every draw per sample from its `sample_id`: each eval epoch replays the
same draws, a sample's draws don't depend on its batch (hence not on the GPU count), and
the global RNG (which drives training) is left alone."""
import pytest
import torch

from conftest import tiny_module

D, L, N = 16, 8, 16


def _module(eval_seed=0):
    return tiny_module(levels=L, width=N, sampling_method="euler",
                       num_sampling_steps=3, eval_seed=eval_seed).eval()


def _batch(ids=(7, 3, 11, 42)):
    g = torch.Generator().manual_seed(0)
    bsz = len(ids)
    batch = {"target": torch.randn(bsz, 1, L, N, generator=g),
             "raw_W": torch.tensor([16, 9, 12, 5][:bsz]), "channel_names": ["iwc"],
             "sample_id": torch.tensor(ids)}
    return batch, (torch.randn(bsz, N, D, generator=g), None)


def _eval(model, batch, cond):
    ids = model._eval_ids(batch)
    t = model.sample_t(len(ids), ids=ids)
    loss = model.fm_loss(batch, cond=cond, ids=ids)
    pred = model.generate(cond[0], cond[1], ids=ids)
    return t, loss, pred


@torch.no_grad()
def test_eval_epochs_replay_identical_draws():
    model, (batch, cond) = _module(), _batch()
    for x, y in zip(_eval(model, batch, cond), _eval(model, batch, cond)):
        assert torch.equal(x, y)


@torch.no_grad()
def test_draws_follow_the_sample_not_the_batch():
    """Split / reordered batches (another GPU count) give each sample the same draws."""
    model = _module()
    shape = (1, L, N)
    full = model._eval_draw(torch.randn, torch.tensor([7, 3, 11, 42]), 1, shape, "cpu")
    part = model._eval_draw(torch.randn, torch.tensor([42, 3]), 1, shape, "cpu")
    assert torch.equal(part[0], full[3]) and torch.equal(part[1], full[1])
    t_full = model.sample_t(4, ids=torch.tensor([7, 3, 11, 42]))
    t_part = model.sample_t(2, ids=torch.tensor([11, 7]))
    assert torch.equal(t_part, t_full[[2, 0]])


@torch.no_grad()
def test_streams_and_samples_are_distinct():
    model = _module()
    ids = torch.tensor([7, 3])
    a = model._eval_draw(torch.randn, ids, 1, (L, N), "cpu")
    b = model._eval_draw(torch.randn, ids, 2, (L, N), "cpu")
    assert not torch.equal(a, b) and not torch.equal(a[0], a[1])
    assert not torch.equal(_module(eval_seed=1)._eval_draw(torch.randn, ids, 1, (L, N), "cpu"), a)


@torch.no_grad()
def test_eval_draws_leave_global_rng_alone():
    model, (batch, cond) = _module(), _batch()
    state = torch.get_rng_state()
    _eval(model, batch, cond)
    assert torch.equal(torch.get_rng_state(), state)


@torch.no_grad()
def test_eval_seed_none_falls_back_to_global_rng():
    model, (batch, cond) = _module(eval_seed=None), _batch()
    assert model._eval_ids(batch) is None
    a = model.fm_loss(batch, cond=cond, ids=None)
    b = model.fm_loss(batch, cond=cond, ids=None)
    assert not torch.equal(a, b)


def test_seed_fields_are_range_checked():
    """The 32-bit packing must reject values that would spill into a neighbour field."""
    model = _module()
    with pytest.raises(ValueError, match="sample_id"):
        model._eval_draw(torch.randn, torch.tensor([2 ** 20]), 1, (L,), "cpu")
    with pytest.raises(ValueError, match="stream"):
        model._eval_draw(torch.randn, torch.tensor([0]), 16, (L,), "cpu")
    with pytest.raises(ValueError, match="eval_seed"):
        _module(eval_seed=256)._eval_draw(torch.randn, torch.tensor([0]), 1, (L,), "cpu")
