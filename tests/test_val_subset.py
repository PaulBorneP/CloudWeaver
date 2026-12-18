from types import SimpleNamespace

import pytest
from torch.utils.data import Dataset

from cloudweaver.data.datamodule import SingleDataModule
from cloudweaver.model.flow_matching_module import Module


class _Range(Dataset):
    def __init__(self, n, transforms=None):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


def _datamodule(subsets, n=100):
    ds = lambda transforms: _Range(n)
    tf = {"order": ["noop"], "noop": lambda d: d}
    dm = SingleDataModule(
        datasets={"train": ds, "valid": ds, "test": ds},
        loaders={}, transforms={"train": tf, "valid": tf, "test": tf},
        subsets=subsets)
    dm.setup()
    return dm


def test_no_subset_keeps_full_split():
    assert len(_datamodule(None).valid_set) == 100
    assert len(_datamodule({"valid": {"size": None, "seed": None}}).valid_set) == 100


def test_first_n_subset():
    dm = _datamodule({"valid": {"size": 32, "seed": None}})
    assert list(dm.valid_set.indices) == list(range(32))
    assert len(dm.train_set) == 100


def test_seeded_subset_is_fixed_sorted_and_spread():
    a = _datamodule({"valid": {"size": 32, "seed": 0}}).valid_set.indices
    b = _datamodule({"valid": {"size": 32, "seed": 0}}).valid_set.indices
    c = _datamodule({"valid": {"size": 32, "seed": 1}}).valid_set.indices
    assert a == b and a != c
    assert a == sorted(a) and len(set(a)) == 32
    assert a != list(range(32))


def test_subset_larger_than_split_is_clamped():
    assert len(_datamodule({"valid": {"size": 1000, "seed": 3}}).valid_set) == 100


@pytest.mark.parametrize("cap, world, expect", [
    (None, 1, 760), (None, 2, 380),
    (100, 1, 100), (100, 2, 50), (101, 2, 51),
])
def test_gen_batch_cap_counts_global_batches(cap, world, expect):
    m = SimpleNamespace(max_val_gen_batches=cap,
                        trainer=SimpleNamespace(world_size=world))
    n_rank_batches = 760 // world
    assert sum(Module._gen_batch(m, i) for i in range(n_rank_batches)) == expect
