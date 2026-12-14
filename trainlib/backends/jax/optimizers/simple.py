"""Single-stage Optax optimizer for NNX estimators."""

import optax
from flax import nnx

from trainlib.objective import ObjectiveData
from trainlib.backends.jax.estimator import JaxEstimator
from trainlib.backends.jax.optimizer import JaxOptimizer


class SimpleJaxOptimizer[D: ObjectiveData, E: JaxEstimator](
    JaxOptimizer[D, E]
):
    """Simple ``Loss`` constructing a JAX criterion."""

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
        """Build the NNX optimizer using the instance parameter filter."""
        return (self._prepare_optimizer(self.transformation, wrt=self.wrt),)
