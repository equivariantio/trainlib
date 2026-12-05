"""Registered datasets."""

from domainlib.dataset import BatchedDataset
from domainlib.datasets.records import RecordDataset

from trainlib.registry import ClassRegistry
from trainlib.datasets.memory import NumpyRandomXYDataset

dataset_map: ClassRegistry[BatchedDataset] = ClassRegistry(
    "trainlib.datasets",
    BatchedDataset,
    {
        "random_xy_dataset": NumpyRandomXYDataset,
        "record_dataset": RecordDataset,
    },
)
