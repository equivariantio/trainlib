"""Single-stage JAX losses over per-example or per-target criteria."""

from abc import abstractmethod
from math import prod
from typing import Literal
from collections.abc import Callable

import jax.numpy as jnp
from jax import Array

from trainlib.loss import Apply
from trainlib.objective import (
    ObjectiveData,
    SupervisedObjectiveData,
    UnsupervisedObjectiveData,
)
from trainlib.backends.jax.loss import JaxLoss
from trainlib.backends.jax.estimator import (
    JaxEstimator,
    SupervisedJaxEstimator,
    UnsupervisedJaxEstimator,
)


class SimpleJaxLoss[E: JaxEstimator, D: ObjectiveData](JaxLoss[E, D]):
    """Reduce an element-wise criterion and report a weighted batch mean."""

    def __init__(
        self,
        criterion: Callable[..., Array],
        *,
        reduction: Literal["mean", "sum"] = "mean",
    ) -> None:
        if reduction not in ("mean", "sum"):
            raise ValueError("Expected mean or sum reduction")
        super().__init__()
        self.criterion = criterion
        self.reduction = reduction

    @abstractmethod
    def _values(self, estimator: E, data: D) -> Array: ...

    @abstractmethod
    def _value_shape(self, data: D) -> tuple[int, ...]: ...

    def term(self, estimator: E, data: D) -> tuple[Array]:
        """Compute the scalar objective for this stage."""
        values = self._values(estimator, data)
        if values.shape != self._value_shape(data) or not values.size:
            raise ValueError("Criterion returned an unexpected loss shape")
        value = (
            jnp.mean(values) if self.reduction == "mean" else jnp.sum(values)
        )
        return (value,)

    def flow(self, apply: Apply[E, D, Array]) -> None:
        """Apply the criterion in a single optimizer stage."""
        apply(self.term)

    def reporting_statistics(
        self, value: Array, term: int, data: D
    ) -> tuple[float, float]:
        """Report the sum and element count, regardless of optimization reduction."""
        del term
        weight = float(prod(self._value_shape(data)))
        total = float(value)
        if self.reduction == "mean":
            total *= weight
        return total, weight


class UnsupervisedJaxLoss[
    E: UnsupervisedJaxEstimator,
    D: UnsupervisedObjectiveData[Array],
](SimpleJaxLoss[E, D]):
    """Use a unary criterion that returns one value per input example."""

    def _values(self, estimator: E, data: D) -> Array:
        return self.criterion(estimator(data)[0])

    def _value_shape(self, data: D) -> tuple[int, ...]:
        return (data["inputs"].shape[0],)


class SupervisedJaxLoss[
    E: SupervisedJaxEstimator,
    D: SupervisedObjectiveData[Array, Array],
](UnsupervisedJaxLoss[E, D]):
    """Use a prediction-target criterion returning one value per target element."""

    def _values(self, estimator: E, data: D) -> Array:
        return self.criterion(estimator(data)[0], data["labels"])

    def _value_shape(self, data: D) -> tuple[int, ...]:
        return data["labels"].shape
