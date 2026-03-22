"""
This class took me a long time to really settle into. It's a connector, and it
feels redundant in many ways, so I've nearly deleted it several times while
talking through the design. But in total, I think it serves a clear purpose.
Reasons:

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

from typing import Unpack
from collections.abc import Iterator

from torch.utils.data import DataLoader

from trainlib.dataset import BatchedDataset
from trainlib.estimator import EstimatorKwargs
from trainlib.utils.type import LoaderKwargs


class EstimatorDataLoader[B, Kw: EstimatorKwargs]:
    """
    Data loaders for estimators.

    This class exists to connect batched data from datasets to the expected
    representation for estimator methods. Datasets may be developed
    independently from a given model structures, and models should be trainable
    under any such data. We need a way to ensure the batched groups of items we
    get from dataloaders match on a type level, i.e., can be reshaped into the
    expected ``Kw`` signature.

    Note: batch structure ``B`` cannot be directly inferred from type variables
    exposed by ``BatchedDatasets`` (namely ``R`` and ``I``). What's returned by
    a data loader wrapping any such dataset can be arbitrary (depending on the
    ``collate_fn``), with default behavior being fairly consistent under nested
    collections but challenging to accurately type.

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
        self._dataloader = DataLoader(dataset, **dataloader_kwargs)

    def batch_to_est_kwargs(self, batch_data: B) -> Kw:
        """
        .. note::

            Even if we have a concrete shape for the output kwarg dict for base
            estimators (requiring a tensor "inputs" attribute), we don't
            presuppose how a given batch object will map into this dict
            structure.

            return EstimatorKwargs({"inputs":0})
        """

        raise NotImplementedError

    def __iter__(self) -> Iterator[Kw]:
        return map(self.batch_to_est_kwargs, self._dataloader)
