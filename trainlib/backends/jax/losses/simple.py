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
from trainlib.backends.jax.loss import JaxLoss, JaxLossComp, JaxLossKwargs
from trainlib.backends.jax.estimator import (
    JaxEstimator,
    SupervisedJaxEstimator,
    UnsupervisedJaxEstimator,
)


class SimpleJaxLoss[D: ObjectiveData, E: JaxEstimator](JaxLoss[D, E]):
    """Simple single-stage JAX loss."""

    def __init__(
        self,
        criterion: Callable[..., Array] | None = None,
        *,
        reduction: Literal["mean", "sum"] | None = None,
        loss_comp: type[JaxLossComp] | None = None,
        loss_kwargs: JaxLossKwargs | None = None,
    ) -> None:
        """Construct simple JAX loss."""
        if (criterion is None) == (loss_comp is None):
            raise ValueError("Specify one of criterion or loss_comp")
        if loss_comp is not None:
            if reduction is not None:
                raise ValueError("Set the component reduction in loss_kwargs")
            criterion = loss_comp(**(loss_kwargs or {}))
        elif loss_kwargs is not None:
            raise ValueError("loss_kwargs requires loss_comp")

        if isinstance(criterion, JaxLossComp):
            if reduction is not None:
                raise ValueError("Configure reduction on the criterion")
            if criterion.reduction == "none":
                raise ValueError(
                    "Simple JAX loss expects mean or sum reduction"
                )
            super().__init__({"criterion": criterion})
            reduction = criterion.reduction
        else:
            super().__init__()

        if reduction not in (None, "mean", "sum"):
            raise ValueError("Simple JAX loss expects mean or sum reduction")
        assert criterion is not None
        self.reduction = "mean" if reduction is None else reduction
        self.criterion = criterion

    @abstractmethod
    def _values(self, data: D, estimator: E) -> Array: ...

    @abstractmethod
    def _value_shape(self, data: D) -> tuple[int, ...]: ...

    def term(self, data: D, estimator: E) -> tuple[Array]:
        """Single loss stage for the simple scheme."""
        values = self._values(data, estimator)
        if isinstance(self.criterion, JaxLossComp):
            return (values,)
        if values.shape != self._value_shape(data) or not values.size:
            raise ValueError("Criterion returned an unexpected loss shape")
        value = (
            jnp.mean(values) if self.reduction == "mean" else jnp.sum(values)
        )
        return (value,)

    def flow(self, apply: Apply[D, E, Array]) -> None:
        """Apply the single-stage loss flow."""
        apply(self.term)

    def reporting_statistics(
        self, data: D, value: Array, term: int
    ) -> tuple[float, float]:
        """Report the separated loss sums and element count for reporting."""
        del term

        weight = self._reporting_weight(data)
        total = float(value)
        if self.reduction == "mean":
            total *= weight

        return total, weight

    def _reporting_weight(self, data: D) -> float:
        return float(prod(self._value_shape(data)))


class UnsupervisedJaxLoss[
    D: UnsupervisedObjectiveData[Array],
    E: UnsupervisedJaxEstimator,
](SimpleJaxLoss[D, E]):
    """Unary criterion that returns one value per input example."""

    def _values(self, data: D, estimator: E) -> Array:
        return self.criterion(estimator(data)[0])

    def _value_shape(self, data: D) -> tuple[int, ...]:
        return (data["inputs"].shape[0],)


class SupervisedJaxLoss[
    D: SupervisedObjectiveData[Array, Array],
    E: SupervisedJaxEstimator,
](UnsupervisedJaxLoss[D, E]):
    """Prediction-target criterion with supervised reporting."""

    def _values(self, data: D, estimator: E) -> Array:
        return self.criterion(estimator(data)[0], data["labels"])

    def _value_shape(self, data: D) -> tuple[int, ...]:
        return data["labels"].shape

    def _reporting_weight(self, data: D) -> float:
        if isinstance(self.criterion, JaxLossComp):
            return float(self.criterion.reporting_weight(data["labels"]))
        return super()._reporting_weight(data)
