"""PyTorch optimizers registered for run configurations."""

from torch.optim import SGD, Adam, AdamW, Optimizer

from trainlib.registry import ClassRegistry
from trainlib.utils.text import camel_to_snake

_optimizer_comps = (Adam, AdamW, SGD)

optimizer_comp_map = ClassRegistry(
    "trainlib.backends.torch.components.optimizer",
    Optimizer,
    {camel_to_snake(cls.__name__): cls for cls in _optimizer_comps},
)
