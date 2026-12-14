"""Nominal NNX/Optax optimizer base."""

import optax
from jax import Array
from flax import nnx

from trainlib.loss import Loss
from trainlib.objective import ObjectiveData
from trainlib.optimizer import Optimizer
from trainlib.backends.jax.estimator import JaxEstimator


class JaxOptimizer[D: ObjectiveData, E: JaxEstimator](
    Optimizer[E, Loss[D, E, Array], nnx.Optimizer]
):
    """JAX optimizer template built around an ``Estimator`` structure."""

    def _prepare_optimizer(
        self,
        transformation: optax.GradientTransformation,
        *,
        wrt: nnx.filterlib.Filter = nnx.Param,
    ) -> nnx.Optimizer:
        """Create a component for the bound estimator and variable filter."""
        return nnx.Optimizer(self.estimator, transformation, wrt=wrt)
