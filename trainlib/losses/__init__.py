from torch import Tensor
from torch.nn import (
    L1Loss,
    BCELoss,
    MSELoss,
    HuberLoss,
    SmoothL1Loss,
    CrossEntropyLoss,
    BCEWithLogitsLoss,
)

from trainlib.loss import Loss
from trainlib.utils.text import camel_to_snake
from trainlib.utils.type import LossComp
from trainlib.losses.composite import CompositeLoss
from trainlib.losses.supervised import SupervisedLoss
from trainlib.losses.unsupervised import UnsupervisedLoss

_loss_comps: list[type[LossComp]] = [
    MSELoss,
    L1Loss,
    SmoothL1Loss,
    HuberLoss,
    BCELoss,
    BCEWithLogitsLoss,
    CrossEntropyLoss,
]
loss_comp_map: dict[str, type[LossComp]] = {
    camel_to_snake(_loss_comp.__name__): _loss_comp
    for _loss_comp in _loss_comps
}

_losses: list[type[Loss]] = [
    UnsupervisedLoss, SupervisedLoss, CompositeLoss
]
loss_map: dict[str, type[Loss]] = {
    camel_to_snake(_loss.__name__): _loss
    for _loss in _losses
}
