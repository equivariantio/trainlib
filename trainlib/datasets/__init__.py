"""Registered datasets."""

from domainlib.dataset import BatchedDataset

from trainlib.registry import ClassRegistry
from trainlib.utils.text import camel_to_snake
from trainlib.datasets.memory import RandomXYDataset

_datasets = [
    RandomXYDataset,
]
dataset_map = ClassRegistry(
    "trainlib.datasets",
    BatchedDataset,
    {camel_to_snake(_dataset.__name__): _dataset for _dataset in _datasets},
)
