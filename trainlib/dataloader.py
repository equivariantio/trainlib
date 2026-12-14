"""Objective-generic Dataloaders.

Development note: this class has been through a pretty lengthy development
trajectory, despite its fairly simple shape. Initially this operated as a
wrapper around PyTorch's vanilla ``DataLoader``, providing a lightweight shell
that exposed type variables and bounds for integration with ``Trainer`` loops.
The ``batch_to_objective`` map was supplied independently of the loader in
these contexts and was applied explicitly to batches at the loading site.

Since that initial contract, ``BatchedDataset`` has become
``torch``-independent and moved out to ``domainlib``, itself handling quite a
lot of batch loading machinery. The role of the ``DataLoader`` requires dealing
in "dataset batches," which are naturally grouped collections of data items.
Only at the data loader level do we really bake in a notion of reshaping those
organic dataset groupings (type ``B``) into objective-prepped batches for
training (type ``D``). The objective typed batches are effectively fully
generic typed dicts (permitting any contained types), but they provide a
concrete nominal hierarchy for threading data expectations across other package
constructs, like ``Estimator[D, ...]``, ``Loss[D, ...]``, ``Reporter[D, ...]``,
etc.

One other somewhat unintuitive thing to note: ``domainlib``'s dataset offerings
are generic up to their data item type ``I``. "Dataset batches" are then
explicit lists of items ``[I]`` as opposed to some other new shape ``B``. Here
in the ``DataLoader``, we're generic up to a *collated batch type* ``B``.
Expressing a formal typed bridge from ``I -> B`` for general collation is
effectively impossible (it relies on arbitrarily recursive type reshapes given
a single marginal item type), so the output takes on a shape that isn't
expressed using ``I``. This means consumers have to be aware of documented
collation behavior, rather than expecting some informative type constraints.
For the ``DataLoader`` generic itself, there's no reason to thread through an
item type ``I`` because no method can depend on it...*until* collation can be
restricted, which happens concretely only at the ``MemoryDataLoader`` subclass.
"""

from abc import ABC, abstractmethod
from random import Random
from random import shuffle as shuffle_indices
from typing import Any
from collections.abc import Mapping, Callable, Iterator, Sequence

import numpy as np
from domainlib.dataset import BatchedDataset

from trainlib.objective import ObjectiveData


class DataLoader[B, D: ObjectiveData](ABC):
    """DataLoader base, mapping dataset batches to objective data."""

    def __init__(self, dataset: BatchedDataset) -> None:
        self.dataset = dataset

    @abstractmethod
    def iter_batches(self) -> Iterator[B]:
        """Iterate over collated batches."""
        ...

    @abstractmethod
    def batch_to_objective(self, batch_data: B) -> D:
        """Batch processing for objective-aware transformations.

        .. note::

            Even if we have a concrete shape for the output kwarg dict for base
            estimators (requiring a tensor "inputs" attribute), we don't
            presuppose how a given batch object will map into this dict
            structure.

            return EstimatorKwargs({"inputs":0})

        .. admonition:: On ``batch_estimator_map``

            This is an older note from the Trainer; to be evaluated on its
            relevance here.

            Dataloader collate functions are responsible for mapping a
            collection of items into an item of collections, roughly speaking.
            If items are tuples of tensors,

            .. code-block:: text

                [
                    ( [1, 1], [1, 1] ),
                    ( [2, 2], [2, 2] ),
                    ( [3, 3], [3, 3] ),
                ]

            the collate function maps back into the item skeleton, producing a
            single tuple of (stacked) tensors

            .. code-block:: text

                ( [[1, 1],
                   [2, 2],
                   [3, 3]],

                  [[1, 1],
                   [2, 2],
                   [3, 3]] )

            This function should map from batches - which *may* be item shaped,
            i.e., have an ``I`` skeleton, even if stacked items may be
            different on the inside - into objective attributes (type ``D``).
            Collation behavior from a DataLoader (which can be customized)
            doesn't consistently yield a known type shape, however, so it's not
            appropriate to use ``I`` as the callable param type.

        """
        ...

    def __iter__(self) -> Iterator[D]:
        return map(self.batch_to_objective, self.iter_batches())


def collate_numpy(items: list[Any]) -> Any:
    """Collate arrays and numeric values, preserving batch field structure."""
    first = items[0]
    if isinstance(first, Mapping):
        if any(
            not isinstance(item, Mapping) or item.keys() != first.keys()
            for item in items
        ):
            raise ValueError("Batch samples must have matching keys")
        return {
            name: collate_numpy([item[name] for item in items])
            for name in first
        }

    if isinstance(first, (tuple, list)):
        fields = (
            collate_numpy(list(field)) for field in zip(*items, strict=True)
        )
        return tuple(fields) if isinstance(first, tuple) else list(fields)

    if isinstance(first, (str, bytes)) or first is None:
        return items

    return np.stack(items)


class MemoryDataLoader[I, B, D: ObjectiveData](DataLoader[B, D]):
    """Standard in-memory ``DataLoader`` with default NumPy collation."""

    def __init__(
        self,
        dataset: BatchedDataset,
        batch_to_objective: Callable[[B], D],
        *,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int | None = None,
        collate_fn: Callable[[list[I]], B] = collate_numpy,
    ) -> None:
        super().__init__(dataset)
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        self._batch_to_objective = batch_to_objective
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self._rng = None if seed is None else Random(seed)

    def __len__(self) -> int:
        batches, tail = divmod(len(self.dataset), self.batch_size)
        return batches + int(bool(tail) and not self.drop_last)

    def iter_batches(self) -> Iterator[B]:
        size = len(self.dataset)
        indices: Sequence[int] = range(size)
        if self.shuffle:
            order = list(indices)
            shuffle = (
                shuffle_indices if self._rng is None else self._rng.shuffle
            )
            shuffle(order)
            indices = order

        limit = size - size % self.batch_size if self.drop_last else size
        for start in range(0, limit, self.batch_size):
            selected = indices[start : start + self.batch_size]
            items = [self.dataset[i] for i in selected]
            yield self.collate_fn(items)

    def batch_to_objective(self, batch_data: B) -> D:
        return self._batch_to_objective(batch_data)
