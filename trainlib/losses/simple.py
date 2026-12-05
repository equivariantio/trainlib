"""Single-component loss flows specialized by objective input structure."""

from abc import abstractmethod
from typing import Any
from collections.abc import Callable

from trainlib.loss import Loss, Apply
from trainlib.estimator import (
    Estimator,
    SupervisedEstimator,
    UnsupervisedEstimator,
)
from trainlib.objective import (
    ObjectiveData,
    SupervisedObjectiveData,
    UnsupervisedObjectiveData,
)

type LossComp[**P, V] = Callable[P, V]


class SimpleLoss[E: Estimator, D: ObjectiveData, V](Loss[E, D, V]):
    """Simple passthrough ``Loss`` constructing a component criterion."""

    def __init__(self, criterion: LossComp[Any, V]) -> None:
        """Construct simple loss."""
        super().__init__()
        self.criterion = criterion

    @abstractmethod
    def term(self, estimator: E, data: D) -> tuple[V]:
        """Single loss stage to provide in the simple scheme."""
        ...

    def flow(self, apply: Apply[E, D, V]) -> None:
        """Simple loss flow."""
        apply(self.term)


class UnsupervisedLoss[
    E: UnsupervisedEstimator,
    D: UnsupervisedObjectiveData,
    V,
](SimpleLoss[E, D, V]):
    """Unsupervised simple loss."""

    def term(self, estimator: E, data: D) -> tuple[V]:
        """Single loss stage."""
        output = estimator(data)[0]
        return (self.criterion(output),)


class SupervisedLoss[E: SupervisedEstimator, D: SupervisedObjectiveData, V](
    UnsupervisedLoss[E, D, V]
):
    """Supervised simple loss."""

    def term(self, estimator: E, data: D) -> tuple[V]:
        """Single loss stage."""
        output = estimator(data)[0]
        labels = data["labels"]
        return (self.criterion(output, labels),)


class AdversarialLoss[E: SupervisedEstimator, D: SupervisedObjectiveData, V](
    UnsupervisedLoss[E, D, V]
):
    """Adversarial simple loss."""

    def term_a(self, estimator: E, data: D) -> tuple[V]:
        """First loss stage."""
        output = estimator(data)[0]
        labels = data["labels"]
        return (self.criterion(output, labels),)

    def term_b(self, estimator: E, data: D) -> tuple[V]:
        """Second loss stage."""
        output = estimator(data)[0]
        labels = data["labels"]
        return (self.criterion(output, labels),)

    def flow(self, apply: Apply[E, D, V]) -> None:
        """Adversarial loss flow."""
        apply(self.term_a)
        apply(self.term_b)
