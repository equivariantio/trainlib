"""Registered optimizers."""

from trainlib.registry import ClassRegistry
from trainlib.optimizer import Optimizer
from trainlib.utils.text import camel_to_snake
from trainlib.optimizers.simple import SimpleOptimizer
from trainlib.optimizers.adversarial import AdversarialOptimizer

_optimizers: list[type[Optimizer]] = [SimpleOptimizer, AdversarialOptimizer]
optimizer_map = ClassRegistry(
    "trainlib.optimizers",
    Optimizer,
    {
        camel_to_snake(_optimizer.__name__): _optimizer
        for _optimizer in _optimizers
    },
)
