"""Built-in Torch optimizer strategies and their config names."""

from trainlib.registry import ClassRegistry
from trainlib.optimizer import Optimizer
from trainlib.backends.torch.optimizers.simple import SimpleTorchOptimizer
from trainlib.backends.torch.optimizers.adversarial import AdversarialOptimizer

optimizer_map = ClassRegistry(
    "trainlib.optimizers",
    Optimizer,
    {
        "simple_optimizer": SimpleTorchOptimizer,
        "adversarial_optimizer": AdversarialOptimizer,
    },
)
