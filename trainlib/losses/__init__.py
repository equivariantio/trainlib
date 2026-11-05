"""Registered losses."""

from trainlib.loss import Loss
from trainlib.registry import ClassRegistry
from trainlib.utils.text import camel_to_snake
from trainlib.utils.type import LossComp
from trainlib.losses.simple import SimpleLoss, SupervisedLoss, UnsupervisedLoss
from trainlib.losses.composite import CompositeLoss

_losses: list[type[Loss]] = [
    UnsupervisedLoss,
    SupervisedLoss,
    CompositeLoss,
]
loss_map = ClassRegistry(
    "trainlib.losses",
    Loss,
    {camel_to_snake(_loss.__name__): _loss for _loss in _losses},
)
