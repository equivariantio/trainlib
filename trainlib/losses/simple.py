"""Single-component loss flows specialized by objective input structure."""

from abc import abstractmethod
from typing import Any

from trainlib.loss import Loss, Apply, LossComp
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


class SimpleLoss[D: ObjectiveData, E: Estimator, V](Loss[D, E, V]):
    """Simple passthrough ``Loss`` constructing a component criterion."""

    def __init__(self, criterion: LossComp[Any, V]) -> None:
        """Construct simple loss."""
        super().__init__()
        self.criterion = criterion

    @abstractmethod
    def term(self, data: D, estimator: E) -> tuple[V]:
        """Single loss stage to provide in the simple scheme."""
        ...

    def flow(self, apply: Apply[D, E, V]) -> None:
        """Apply the single-stage loss flow."""
        apply(self.term)


class UnsupervisedLoss[
    D: UnsupervisedObjectiveData,
    E: UnsupervisedEstimator,
    V,
](SimpleLoss[D, E, V]):
    """Unsupervised simple loss."""

    def term(self, data: D, estimator: E) -> tuple[V]:
        """Single loss stage."""
        output = estimator(data)[0]
        return (self.criterion(output),)


class SupervisedLoss[D: SupervisedObjectiveData, E: SupervisedEstimator, V](
    UnsupervisedLoss[D, E, V]
):
    """Supervised simple loss."""

    def term(self, data: D, estimator: E) -> tuple[V]:
        """Single loss stage."""
        output = estimator(data)[0]
        labels = data["labels"]
        return (self.criterion(output, labels),)


class AdversarialLoss[D: SupervisedObjectiveData, E: SupervisedEstimator, V](
    UnsupervisedLoss[D, E, V]
):
    """Adversarial simple loss."""

    def term_a(self, data: D, estimator: E) -> tuple[V]:
        """First loss stage."""
        output = estimator(data)[0]
        labels = data["labels"]
        return (self.criterion(output, labels),)

    def term_b(self, data: D, estimator: E) -> tuple[V]:
        """Second loss stage."""
        output = estimator(data)[0]
        labels = data["labels"]
        return (self.criterion(output, labels),)

    def flow(self, apply: Apply[D, E, V]) -> None:
        """Adversarial loss flow."""
        apply(self.term_a)
        apply(self.term_b)
