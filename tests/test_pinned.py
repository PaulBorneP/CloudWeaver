"""Pinned plot scenes: read by sample_id, in the given order, past any Subset."""
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from torch.utils.data import Subset

from cloudweaver.callbacks.pinned import read_by_ids


class _DS:
    df = pd.DataFrame({"internal:current_id": [7, 3, 9, 5]})

    def __len__(self):
        return 4

    def __getitem__(self, i):
        return {"image": torch.full((2, 2), float(i)), "sample_id": int(self.df.iloc[i, 0]),
                "channel_names": ["iwc"]}


def test_read_by_ids_order_and_subset():
    dm = SimpleNamespace(valid_set=Subset(_DS(), [0, 1]))     # 9 is outside the subset
    b = read_by_ids(dm, "val", [9, 7], "cpu")
    assert b["sample_id"].tolist() == [9, 7]
    assert b["image"][:, 0, 0].tolist() == [2.0, 0.0]
    with pytest.raises(KeyError):
        read_by_ids(dm, "val", [4], "cpu")
