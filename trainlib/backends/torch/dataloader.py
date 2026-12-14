"""Objective batch mapping over PyTorch's data-loading implementation."""

from typing import cast, Unpack
from collections.abc import Iterator

from torch.utils.data import DataLoader as NativeDataLoader
from torch.utils.data import TensorDataset
from domainlib.dataset import BatchedDataset

from trainlib.objective import ObjectiveData
from trainlib.dataloader import DataLoader
from trainlib.backends.torch.type import LoaderKwargs


class TorchDataLoader[B, D: ObjectiveData](DataLoader[B, D]):
    """Wrapped torch DataLoader providing a native data loader passthrough."""

    def __init__(
        self, dataset: BatchedDataset, **kwargs: Unpack[LoaderKwargs]
    ) -> None:
        super().__init__(dataset)
        self._dataloader = NativeDataLoader(
            cast(TensorDataset, dataset), **kwargs
        )

    def __len__(self) -> int:
        return len(self._dataloader)

    def iter_batches(self) -> Iterator[B]:
        return iter(self._dataloader)
