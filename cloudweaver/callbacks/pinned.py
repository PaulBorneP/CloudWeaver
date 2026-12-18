"""The plot callbacks' fixed scenes, by `sample_id` (the parquet's `internal:current_id`), so they
do not move with the batch size, rank count or subset. Read from the split's dataset past any
`Subset`.
"""
import torch
from torch.utils.data import Subset

from cloudweaver.data.collate import channel_names_collate

# dataset attribute on the datamodule, per split (`valid_set`, not `val_set`)
SPLIT_ATTR = {"train": "train_set", "val": "valid_set", "test": "test_set"}


def read_by_ids(datamodule, split, sample_ids, device):
    """The `sample_ids` scenes of `split` as one collated batch on `device`, in that order."""
    dataset = getattr(datamodule, SPLIT_ATTR[split], None)
    if dataset is None:
        raise RuntimeError(f"pinned {split} scenes need `datamodule.{SPLIT_ATTR[split]}`, "
                           "which is not set")
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    pos = {int(i): p for p, i in enumerate(dataset.df["internal:current_id"])}
    missing = [i for i in sample_ids if int(i) not in pos]
    if missing:
        raise KeyError(f"sample_ids {missing} are not in the {split} split")
    idxs = [pos[int(i)] for i in sample_ids]
    samples = (dataset.__getitems__(idxs) if hasattr(dataset, "__getitems__")
               else [dataset[i] for i in idxs])
    return {k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in channel_names_collate(samples).items()}
