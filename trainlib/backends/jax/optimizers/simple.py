"""Single-stage Optax optimizer for NNX estimators."""

import optax
from flax import nnx

from trainlib.objective import ObjectiveData
from trainlib.backends.jax.estimator import JaxEstimator
from trainlib.backends.jax.optimizer import JaxOptimizer


class SimpleJaxOptimizer[E: JaxEstimator, D: ObjectiveData](
    JaxOptimizer[E, D]
):
    """Initialize one optimizer component after binding the estimator."""

    def __init__(
        self,
        transformation: optax.GradientTransformation,
        *,
        wrt: nnx.filterlib.Filter = nnx.Param,
    ) -> None:
        super().__init__()
        self.transformation = transformation
        self.wrt = wrt

    def build_components(self) -> tuple[nnx.Optimizer]:
        """Build the NNX optimizer for the requested parameter filter."""
        return (self._prepare_optimizer(self.transformation, wrt=self.wrt),)
