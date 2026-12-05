"""Registered JAX estimators. Config constructors receive a seeded ``rngs``."""

from trainlib.registry import ClassRegistry
from trainlib.backends.jax.estimator import JaxEstimator
from trainlib.backends.jax.estimators.mlp import MLP as MLP

estimator_map: ClassRegistry[JaxEstimator] = ClassRegistry(
    "trainlib.backends.jax.estimators", JaxEstimator, {"mlp": MLP}
)
