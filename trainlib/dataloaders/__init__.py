"""Registered dataloaders."""

from trainlib.registry import ClassRegistry
from trainlib.dataloader import DataLoader
from trainlib.utils.text import camel_to_snake
from trainlib.dataloaders.memory import (
    SupervisedDataLoader,
    UnsupervisedDataLoader,
)

_dataloaders = [
    SupervisedDataLoader,
    UnsupervisedDataLoader,
]
dataloader_map: ClassRegistry[DataLoader] = ClassRegistry(
    "trainlib.dataloaders",
    DataLoader,
    {
        camel_to_snake(_dataloader.__name__): _dataloader
        for _dataloader in _dataloaders
    },
)
