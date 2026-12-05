"""Shared estimator definitions and generic plugin discovery."""

from trainlib.registry import ClassRegistry
from trainlib.estimator import Estimator

# Built-in estimator names are resolved by the selected backend's registry.
estimator_map: ClassRegistry[Estimator] = ClassRegistry(
    "trainlib.estimators", Estimator, {}
)
