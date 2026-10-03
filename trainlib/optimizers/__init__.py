from torch import Tensor
from torch.optim import SGD, Adam, AdamW

from trainlib.loss import Loss
from trainlib.optimizer import Optimizer
from trainlib.utils.text import camel_to_snake
from trainlib.utils.type import OptimizerComp
from trainlib.optimizers.simple import SimpleOptimizer

_optimizer_comps: list[type[OptimizerComp]] = [
    Adam, AdamW, SGD
]
optimizer_comp_map: dict[str, type[OptimizerComp]] = {
    camel_to_snake(_optimizer_comp.__name__): _optimizer_comp
    for _optimizer_comp in _optimizer_comps
}

_optimizers: list[type[Optimizer]] = [
    SimpleOptimizer,
]
optimizer_map: dict[str, type[Optimizer]] = {
    camel_to_snake(_optimizer.__name__): _optimizer
    for _optimizer in _optimizers
}
