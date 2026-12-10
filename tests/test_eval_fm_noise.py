"""evaluate_fdl_fm.py seeds each initial noise by (seed, sample_id, member) alone, so the
speed knobs `--hardware` sets (scenes per batch, members per denoiser call) and the rank
count do not change the draws. In fp32 on CPU the curtains match too; on GPU in bf16 they
agree up to kernel rounding. weave's oracle arm draws member m of a scene as the `oracle`
command does."""
import torch

from cloudweaver.evaluate.common import member_noise, sample_batch
from cloudweaver.evaluate.weave import batch_seeds, oracle
from cloudweaver.utils.seeding import derive_seed

from conftest import tiny_module

D, L, N = 16, 8, 16
SHAPE = (1, L, N)


def _module():
    return tiny_module(levels=L, width=N, sampling_method="euler",
                       num_sampling_steps=3).eval()


def _batch(ids):
    g = torch.Generator().manual_seed(0)
    return {"image": torch.randn(len(ids), N, D, generator=g),
            "overpass_mask": None, "sample_id": torch.tensor(ids)}


def test_member_noise_independent_of_chunking_and_batch():
    ids = torch.tensor([7, 3, 11, 42])
    full = member_noise(ids, range(4), SHAPE, seed=0, device="cpu")       # [4 * B, ...]
    chunks = torch.cat([member_noise(ids, range(0, 3), SHAPE, 0, "cpu"),
                        member_noise(ids, range(3, 4), SHAPE, 0, "cpu")])
    assert torch.equal(full, chunks)
    # sample 11 (position 2) member 1, drawn alone, in another batch
    alone = member_noise(torch.tensor([11]), [1], SHAPE, 0, "cpu")
    assert torch.equal(full.view(4, 4, *SHAPE)[1, 2], alone[0])


def test_member_noise_distinct_per_member_sample_and_seed():
    ids = torch.tensor([7, 3])
    z = member_noise(ids, range(2), SHAPE, 0, "cpu")
    flat = z.flatten(1)
    assert torch.cdist(flat, flat).fill_diagonal_(1.0).min() > 0.1
    assert not torch.equal(z, member_noise(ids, range(2), SHAPE, 1, "cpu"))


@torch.no_grad()
def test_sample_batch_independent_of_member_chunk_and_batch_split():
    torch.manual_seed(0)
    model, ids = _module(), [7, 3, 11, 42]
    kw = dict(n_ensemble=4, seed=0, autocast_ctx=torch.no_grad())
    ref = sample_batch(model, _batch(ids), member_chunk=1, **kw)          # [N, B, 1, L, N]
    assert ref.shape == (4, 4, *SHAPE)
    torch.testing.assert_close(sample_batch(model, _batch(ids), member_chunk=4, **kw), ref)
    torch.testing.assert_close(sample_batch(model, _batch(ids), member_chunk=3, **kw), ref)
    full = _batch(ids)
    half = lambda sl: {k: v if v is None else v[sl] for k, v in full.items()}
    halves = torch.cat([sample_batch(model, half(slice(0, 2)), member_chunk=4, **kw),
                        sample_batch(model, half(slice(2, 4)), member_chunk=4, **kw)], dim=1)
    torch.testing.assert_close(halves, ref)


@torch.no_grad()
def test_sample_batch_padding_returns_the_real_scenes_unchanged():
    torch.manual_seed(0)
    model, full = _module(), _batch([7, 3, 11])
    kw = dict(n_ensemble=2, member_chunk=2, seed=0, autocast_ctx=torch.no_grad())
    padded = sample_batch(model, full, pad_to=8, **kw)
    assert padded.shape[:2] == (2, 3)
    torch.testing.assert_close(padded, sample_batch(model, full, **kw))


def test_sweep_row_seeds_are_the_oracle_member_seeds():
    """Row s * M + m of a sweep batch (scene s, member m) gets derive_seed(seed, id_s, m), the
    seed of member m in `member_noise`."""
    ids, M = [7, 3, 11], 4
    seeds = batch_seeds(5, ids, M)
    assert seeds == [derive_seed(5, i, m) for i in ids for m in range(M)]
    z = member_noise(torch.tensor(ids), range(M), SHAPE, 5, "cpu").view(M, len(ids), *SHAPE)
    for s, i in enumerate(ids):
        for m in range(M):
            g = torch.Generator().manual_seed(seeds[s * M + m])
            assert torch.equal(torch.randn(SHAPE, generator=g), z[m, s])


@torch.no_grad()
def test_sweep_oracle_is_the_oracle_command():
    torch.manual_seed(0)
    model, ids, M = _module(), [7, 3, 11], 2
    ref = sample_batch(model, _batch(ids), n_ensemble=M, member_chunk=M, seed=0,
                       autocast_ctx=torch.no_grad())                       # [M, S, ...]
    rep = {k: v if v is None else v.repeat_interleave(M, 0) for k, v in _batch(ids).items()}
    got = oracle(model, rep, M, 0, torch.no_grad())                         # [S * M, ...]
    torch.testing.assert_close(got.view(len(ids), M, *SHAPE), ref.transpose(0, 1))
