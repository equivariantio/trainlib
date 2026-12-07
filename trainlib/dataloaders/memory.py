"""In-memory dataloader hierarchy.

Development note: recall that ``DataLoaders`` are generic in two type
variables: ``B`` their batch type, and ``D`` their objective attribute
structure they yield during iteration.
"""

from typing import Any, Unpack, TypedDict
from collections.abc import Callable, Sequence

from domainlib.dataset import BatchedDataset

from trainlib.objective import (
    SupervisedObjectiveData,
    UnsupervisedObjectiveData,
)
from trainlib.dataloader import MemoryDataLoader


class MemoryLoaderKwargs(TypedDict, total=False):
    batch_size: int
    shuffle: bool
    drop_last: bool
    seed: int | None
    collate_fn: Callable[[list[Any]], Sequence[object]]


def unsupervised_batch(
    batch: Sequence[object],
) -> UnsupervisedObjectiveData[Any]:
    """Read the input field of a collated batch."""
    return UnsupervisedObjectiveData[Any](inputs=batch[0])


def supervised_batch(
    batch: Sequence[object],
) -> SupervisedObjectiveData[Any, Any]:
    """Read the input and label fields of a collated batch."""
    return SupervisedObjectiveData[Any, Any](inputs=batch[0], labels=batch[1])


class UnsupervisedDataLoader[I](
    MemoryDataLoader[Any, Sequence[object], UnsupervisedObjectiveData[I]]
):
    def __init__(
        self,
        dataset: BatchedDataset,
        **kwargs: Unpack[MemoryLoaderKwargs],
    ) -> None:
        super().__init__(dataset, unsupervised_batch, **kwargs)


class SupervisedDataLoader[I, L](
    MemoryDataLoader[Any, Sequence[object], SupervisedObjectiveData[I, L]]
):
    def __init__(
        self,
        dataset: BatchedDataset,
        **kwargs: Unpack[MemoryLoaderKwargs],
    ) -> None:
        super().__init__(dataset, supervised_batch, **kwargs)
