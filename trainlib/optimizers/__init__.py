"""Registered optimizers."""

from trainlib.registry import ClassRegistry
from trainlib.optimizer import Optimizer

optimizer_map = ClassRegistry("trainlib.optimizers", Optimizer, {})
