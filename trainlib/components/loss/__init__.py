from torch.nn import (
    L1Loss,
    Module,
    BCELoss,
    MSELoss,
    HuberLoss,
    SmoothL1Loss,
    CrossEntropyLoss,
    BCEWithLogitsLoss,
)

from trainlib.utils.text import camel_to_snake

_loss_comps: list[type[Module]] = [
    MSELoss,
    L1Loss,
    SmoothL1Loss,
    HuberLoss,
    BCELoss,
    BCEWithLogitsLoss,
    CrossEntropyLoss,
]
loss_comp_map: dict[str, type[Module]] = {
    camel_to_snake(_loss_comp.__name__): _loss_comp
    for _loss_comp in _loss_comps
}
