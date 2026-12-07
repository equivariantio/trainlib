"""JAX loss strategies with optional NNX state."""

from typing import Any, Self, Unpack
from collections.abc import Mapping

import jax
import jax.numpy as jnp
from jax import Array
from flax import nnx

from trainlib.loss import Loss, LossComp, LossKwargs
from trainlib.objective import ObjectiveData
from trainlib.backends.jax.estimator import _ModuleMeta, JaxEstimator


class JaxLossKwargs(LossKwargs, total=False):
    """Common options for a JAX criterion."""


class JaxLossComp[**P](nnx.Module, LossComp[P, Array], metaclass=_ModuleMeta):
    """NNX criterion with a shared reduction and reporting contract."""

    def __init__(self, **kwargs: Unpack[JaxLossKwargs]) -> None:
        self.reduction = kwargs.get("reduction", "mean")
        if self.reduction not in ("none", "mean", "sum"):
            raise ValueError("Expected none, mean, or sum reduction")

    def _reduce(self, values: Array, weight: Array | int) -> Array:
        if self.reduction == "none":
            return values

        total = jnp.sum(values)
        return total / weight if self.reduction == "mean" else total

    def reporting_weight(self, labels: Array) -> Array | int:
        """Return the supervised mean's denominator."""
        return labels.size


class JaxLoss[D: ObjectiveData, E: JaxEstimator](
    nnx.Module, Loss[D, E, Array], metaclass=_ModuleMeta
):
    """Base JAX loss class.

    Registered criterion modules are placed in the NNX graph for device
    placement, mode changes, batch JIT, and Trainer checkpoints.

    Note that the entire ``JaxLoss`` class inherits from ``nnx.Module`` (as do
    its components) since the whole object is passed into the JIT pipeline in
    the ``JaxTrainer``. That is, ``._execute_flow`` is wrapped in
    ``nnx.jit(...)`` and called in the temporary ``execute(...)`` function,
    with the whole ``objective`` passed into that invocation.
    """

    def __init__(
        self, module_map: Mapping[str, JaxLossComp] | None = None
    ) -> None:
        self.modules = nnx.Dict(dict(module_map or {}))

    def to(self, device: jax.Device) -> Self:
        """Move the loss graph's variables to the given device."""
        nnx.update(self, jax.device_put(nnx.state(self), device))
        return self

    def train(self, mode: bool = True, **attributes: Any) -> Self:
        """Set training or evaluation mode."""
        if mode:
            return super().train(**attributes)
        return super().eval(**attributes)
