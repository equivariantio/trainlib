"""Objective-generic Dataloaders.

Development note: this class took me a long time to really settle into. It's a
connector, and it feels redundant in many ways, so I've nearly deleted it
several times while talking through the design. But in total, I think it serves
a clear purpose. Reasons:

- Need a typed dataloader, even if I know the type of my attached transform
- Need a new scope that uses the same base dataset without interfering with the
  transform attribute; a design that sets or relies on that is subject to
  conflict

- Why not just use vanilla DataLoaders?

  I'd like to, but the two reasons above make it clear why this is challenging:
  I don't get static checks on the structures returned during iteration, and
  while you can control ad hoc data transforms via dataset ``post_transforms``,
  things can get messy if you need to do that for many transforms using the
  same dataset (without copying). Simplest way around this is just a new scope
  with the same underlying dataset instance and a transform wrapper around the
  iterator; no interference with object attributes.

This is really just meant as the minimum viable logic needed to accomplish the
above - it's a very lightweight wrapper on the base ``DataLoader`` object.
There's an explicit type upper bound ``Kw: EstimatorKwargs``, but it is
otherwise a completely general transform over dataloader batches, highlighting
that it's *mostly* here to place nice with type checks.
"""

from abc import ABC, abstractmethod
from typing import Unpack
from collections.abc import Iterator

from torch.utils.data import DataLoader as TorchDataLoader
from domainlib.dataset import BatchedDataset

from trainlib.objective import ObjectiveData
from trainlib.utils.type import LoaderKwargs


class DataLoader[B, D: ObjectiveData](ABC):
    """Data loaders for objectives.

    This class exists to connect batched data from datasets to the expected
    representation for objectives. Datasets may be developed independently from
    a given model/loss/etc structure, but we still want our core training
    pipelines to support any such data representation. We need a way to ensure
    the batched groups of items we get from DataLoaders match on a type level,
    i.e., can be reshaped into the expected ``D`` signature.

    Note: batch structure ``B`` cannot be directly inferred from type variables
    exposed by ``BatchedDatasets`` (namely ``R`` and ``I``). What's returned by
    a DataLoader wrapping any such dataset *can ultimately be arbitrary*
    (depending on the ``collate_fn``), hence our need to introduce the batch
    type variable ``B`` with this class. The default collate behavior is
    *fairly* consistent under nested collections, but remains challenging to
    accurately type, so this in-house DataLoader primarily serves as a ``B ->
    D`` bridge.

    .. todo::

        To log (have changed for Trainer):

        - New compact eval pipeline for train/val/auxiliary dataloaders.
          Somewhat annoying logic, but handled consistently
        - Convergence tracker will dynamically use training loss (early
          stopping) when a validation set isn't provided. Same mechanics for
          stagnant epochs (although early stopping is generally a little more
          nuanced, having a rate-based stopper, b/c train loss generally quite
          monotonic). So that's to be updated, plus room for possible model
          selection strategies later.
        - Logging happens at each batch, but we append to an epoch-indexed list
          and later average. There was a bug in the last round of testing that
          I didn't pick up where I was just overwriting summaries using the
          last seen batch.
        - Reworked general dataset/dataloader handling for main train loop, now
          accepting objects of this class to bridge estimator and dataset
          communication. This cleans up the batch mapping model.
        - TODO: implement a version of this that canonically works with the
          device passing plus EstimatorKwargs input; this is the last fuzzy bit
          I think.
    """

    def __init__(
        self,
        dataset: BatchedDataset,
        **dataloader_kwargs: Unpack[LoaderKwargs],
    ) -> None:
        self._dataloader = TorchDataLoader(dataset, **dataloader_kwargs)

    @property
    def dataset(self) -> BatchedDataset:
        """Dataset supplying loader batches."""
        return self._dataloader.dataset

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
        return map(self.batch_to_objective, self._dataloader)
