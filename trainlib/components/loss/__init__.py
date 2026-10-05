from torch.nn import (
    L1Loss,
    BCELoss,
    MSELoss,
    HuberLoss,
    SmoothL1Loss,
    CrossEntropyLoss,
    BCEWithLogitsLoss,
)

from trainlib.utils.text import camel_to_snake
from trainlib.utils.type import LossComp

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
