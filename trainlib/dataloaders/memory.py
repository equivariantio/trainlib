"""
Development note: recall that ``DataLoaders`` are generic in two type
variables: ``B`` their batch type, and ``Kw`` their objective attribute
structure they yield during iteration.

class UnsupervisedDataLoader[I](
    DataLoader[Sequence[object], UnsupervisedObjectiveData[I]]
):

class SupervisedDataLoader[I, L](
    DataLoader[Sequence[object], SupervisedObjectiveData[I, L]]
):
"""

from collections.abc import Sequence

from trainlib.objective import (
    SupervisedObjectiveData,
    UnsupervisedObjectiveData,
)
from trainlib.dataloader import DataLoader


class UnsupervisedDataLoader[I](
    DataLoader[Sequence[object], UnsupervisedObjectiveData[I]]
):
    def batch_to_objective(
        self, batch_data: Sequence[object],
    ) -> UnsupervisedObjectiveData[I]:
        return UnsupervisedObjectiveData(
            inputs=batch_data[0],
        )


class SupervisedDataLoader[I, L](
    DataLoader[Sequence[object], SupervisedObjectiveData[I, L]]
):
    def batch_to_objective(
        self, batch_data: Sequence[object],
    ) -> SupervisedObjectiveData[I, L]:
        return SupervisedObjectiveData[I, L](
            inputs=batch_data[0],
            labels=batch_data[1],
        )
