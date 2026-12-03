from collections import OrderedDict
from typing import Dict, List, Optional, Union

from omegaconf import DictConfig
from lightning.pytorch import LightningDataModule
import torch
from torch.utils.data import DataLoader, Dataset, Subset
try:
    from cloudweaver.data.transforms import TransformsWrapper
except:
    import pyrootutils

    root = pyrootutils.setup_root(
        indicator=[".git",],
        search_from=__file__,
        pythonpath=True,
    )
    from cloudweaver.data.transforms import TransformsWrapper


class SingleDataModule(LightningDataModule):
    """Train / valid / test datasets and loaders from Hydra configs."""

    def __init__(
        self, datasets: DictConfig, loaders: DictConfig, transforms: DictConfig,
        subsets: Optional[DictConfig] = None,
    ) -> None:
        """datasets, loaders, transforms: per-split configs (`_partial_`).
        subsets: optional {split: {size, seed}}: the first `size` samples (seed null) or a seeded draw,
            applied before any DistributedSampler, so independent of the GPU count.
        """

        super().__init__()
        self.cfg_datasets = datasets
        self.cfg_loaders = loaders
        self.transforms = transforms
        self.subsets = subsets or {}
        self.train_set: Optional[Dataset] = None
        self.valid_set: Optional[Dataset] = None
        self.test_set: Optional[Dataset] = None
        self.predict_set: Dict[str, Dataset] = OrderedDict()

    def _get_dataset_(
        self, split_name: str, dataset_name: Optional[str] = None
    ) -> Dataset:
        transforms = TransformsWrapper(self.transforms.get(split_name))
        dataset = self.cfg_datasets.get(split_name)(transforms=transforms)
        sub = self.subsets.get(split_name)
        if sub is None or sub.get("size") is None:
            return dataset
        size = min(int(sub["size"]), len(dataset))
        if sub.get("seed") is None:
            idx = list(range(size))
        else:
            gen = torch.Generator().manual_seed(int(sub["seed"]))
            idx = torch.randperm(len(dataset), generator=gen)[:size].sort().values.tolist()
        return Subset(dataset, idx)

    def setup(self, stage: Optional[str] = None) -> None:
        """Build the datasets (once)."""
        if not self.train_set and not self.valid_set and not self.test_set:
            self.train_set = self._get_dataset_("train")
            self.valid_set = self._get_dataset_("valid")
            self.test_set = self._get_dataset_("test")
        if (stage == "predict") and self.cfg_datasets.get("predict"):
            for dataset_name in self.cfg_datasets.get("predict").keys():
                self.predict_set[dataset_name] = self._get_dataset_(
                    "predict", dataset_name=dataset_name
                )

    # loaders are `_partial_` DataLoaders: bind the dataset
    def train_dataloader(
        self,
    ) -> Union[DataLoader, List[DataLoader], Dict[str, DataLoader]]:
        return self.cfg_loaders.get("train")(self.train_set)

    def val_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        return self.cfg_loaders.get("valid")(self.valid_set)

    def test_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        return self.cfg_loaders.get("test")(self.test_set)

    def predict_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        return [self.cfg_loaders.get("predict")(ds) for ds in self.predict_set.values()]

    def teardown(self, stage: Optional[str] = None):
        pass
