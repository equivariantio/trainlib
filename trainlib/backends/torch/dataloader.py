"""Objective batch mapping over PyTorch's data-loading implementation."""

from typing import Unpack
from collections.abc import Iterator

from torch.utils.data import DataLoader as NativeDataLoader
from domainlib.dataset import BatchedDataset

from trainlib.objective import ObjectiveData
from trainlib.dataloader import DataLoader
from trainlib.backends.torch.type import LoaderKwargs


class TorchDataLoader[B, D: ObjectiveData](DataLoader[B, D]):
    """Keep Torch collation, samplers and workers available to Torch loaders."""

    def __init__(
        self, dataset: BatchedDataset, **kwargs: Unpack[LoaderKwargs]
    ) -> None:
        super().__init__(dataset)
        self._dataloader = NativeDataLoader(dataset, **kwargs)

    def __len__(self) -> int:
        return len(self._dataloader)

    def iter_batches(self) -> Iterator[B]:
        return iter(self._dataloader)
