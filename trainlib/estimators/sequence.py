"""Objective data for supervised sequence estimators."""

from typing import NotRequired

from trainlib.objective import SupervisedObjectiveData


class SequenceObjectiveData[A](SupervisedObjectiveData[A, A]):
    """Batch-major sequences with an optional right-padding mask."""

    padding_mask: NotRequired[A]
