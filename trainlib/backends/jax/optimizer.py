"""Optimizer strategies constructing NNX/Optax components."""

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
    """Build one NNX optimizer per loss stage after model placement.

    Subclasses implement build_components. Optax transformations supply
    updates, clipping, and schedules; each component's wrt filter also
    determines the variables differentiated for its stage.
    """

    def _prepare_optimizer(
        self,
        transformation: optax.GradientTransformation,
        *,
        wrt: nnx.filterlib.Filter = nnx.Param,
    ) -> nnx.Optimizer:
        """Create a component for the bound estimator and variable filter."""
        return nnx.Optimizer(self.estimator, transformation, wrt=wrt)
