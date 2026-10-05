"""
Development note: recall that ``DataLoaders`` are generic in two type
variables: ``B`` their batch type, and ``Kw`` their objective attribute
structure they yield during iteration.

class UnsupervisedDataLoader[I](
    DataLoader[Sequence[object], UnsupervisedObjectiveKwargs[I]]
):

class SupervisedDataLoader[I, L](
    DataLoader[Sequence[object], SupervisedObjectiveKwargs[I, L]]
):
"""

from collections.abc import Sequence

from trainlib.objective import (
    SupervisedObjectiveKwargs,
    UnsupervisedObjectiveKwargs,
)
from trainlib.dataloader import DataLoader


class UnsupervisedDataLoader[I](
    DataLoader[Sequence[object], UnsupervisedObjectiveKwargs[I]]
):
    def batch_to_objective(
        self, batch_data: Sequence[object],
    ) -> UnsupervisedObjectiveKwargs[I]:
        return UnsupervisedObjectiveKwargs(
            inputs=batch_data[0],
        )


class SupervisedDataLoader[I, L](
    DataLoader[Sequence[object], SupervisedObjectiveKwargs[I, L]]
):
    def batch_to_objective(
        self, batch_data: Sequence[object],
    ) -> SupervisedObjectiveKwargs[I, L]:
        return SupervisedObjectiveKwargs[I, L](
            inputs=batch_data[0],
            labels=batch_data[1],
        )
