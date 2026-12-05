"""Staged JAX loss strategies with optional NNX state."""

from typing import Any, Self
from collections.abc import Mapping

import jax
from jax import Array
from flax import nnx

from trainlib.loss import Loss
from trainlib.objective import ObjectiveData
from trainlib.backends.jax.estimator import _ModuleMeta, JaxEstimator


class JaxLoss[E: JaxEstimator, D: ObjectiveData](
    nnx.Module, Loss[E, D, Array], metaclass=_ModuleMeta
):
    """Implement flow and reporting_statistics using scalar JAX losses.

    Registered criterion modules participate in the NNX graph for device
    placement, mode changes, batch JIT, and Trainer checkpoints.

    Stage auxiliaries must be valid JAX pytrees. flow runs in Python, so each
    apply call finishes its parameter update before the next stage executes.
    The initial trainer differentiates estimator parameters only; trainable
    loss parameters are rejected explicitly during preparation.
    """

    def __init__(
        self, module_map: Mapping[str, nnx.Module] | None = None
    ) -> None:
        self.modules = nnx.Dict(dict(module_map or {}))

    def to(self, device: jax.Device) -> Self:
        """Move the loss graph's variables onto a device."""
        nnx.update(self, jax.device_put(nnx.state(self), device))
        return self

    def train(self, mode: bool = True, **attributes: Any) -> Self:
        """Set evaluation or training mode on the loss graph."""
        if mode:
            return super().train(**attributes)
        return super().eval(**attributes)
