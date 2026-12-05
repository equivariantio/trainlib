"""Registered objective loaders using native Torch batching."""

from collections import ChainMap

from trainlib.dataloader import DataLoader
from trainlib.dataloaders import dataloader_map as shared_dataloader_map
from trainlib.backends.torch.dataloaders.memory import (
    SupervisedTorchDataLoader,
    UnsupervisedTorchDataLoader,
)

dataloader_map = ChainMap[str, type[DataLoader]](
    {
        "supervised_data_loader": SupervisedTorchDataLoader,
        "unsupervised_data_loader": UnsupervisedTorchDataLoader,
    },
    shared_dataloader_map,
)
