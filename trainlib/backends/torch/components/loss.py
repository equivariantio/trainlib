"""Explicitly exposed and registered PyTorch loss components.

The current strategy here is to intentionally import and wrap those loss
structures and names that we want to make available as config registry targets.
We *could* hook into the entire ``torch.nn`` subpackage, but it becomes
challenging to verify type shapes short of bringing objects into the nominal
hierarchies.
"""

from typing import cast, Unpack

from torch import nn, Tensor

from trainlib.registry import ClassRegistry
from trainlib.utils.text import camel_to_snake
from trainlib.backends.torch.loss import TorchLossComp, TorchLossKwargs


class SmoothL1LossKwargs(TorchLossKwargs, total=False):
    beta: float


class HuberLossKwargs(TorchLossKwargs, total=False):
    delta: float


class BCELossKwargs(TorchLossKwargs, total=False):
    weight: Tensor | None


class BCEWithLogitsLossKwargs(BCELossKwargs, total=False):
    pos_weight: Tensor | None


class CrossEntropyLossKwargs(TorchLossKwargs, total=False):
    weight: Tensor | None
    ignore_index: int
    label_smoothing: float


class MSELoss(TorchLossComp[[Tensor, Tensor]]):
    def __init__(self, **kwargs: Unpack[TorchLossKwargs]) -> None:
        super().__init__()
        self.component = nn.MSELoss(**kwargs)


class L1Loss(TorchLossComp[[Tensor, Tensor]]):
    def __init__(self, **kwargs: Unpack[TorchLossKwargs]) -> None:
        super().__init__()
        self.component = nn.L1Loss(**kwargs)


class SmoothL1Loss(TorchLossComp[[Tensor, Tensor]]):
    def __init__(self, **kwargs: Unpack[SmoothL1LossKwargs]) -> None:
        super().__init__()
        self.component = nn.SmoothL1Loss(**kwargs)


class HuberLoss(TorchLossComp[[Tensor, Tensor]]):
    def __init__(self, **kwargs: Unpack[HuberLossKwargs]) -> None:
        super().__init__()
        self.component = nn.HuberLoss(**kwargs)


class BCELoss(TorchLossComp[[Tensor, Tensor]]):
    def __init__(self, **kwargs: Unpack[BCELossKwargs]) -> None:
        super().__init__()
        self.component = nn.BCELoss(**kwargs)


class BCEWithLogitsLoss(TorchLossComp[[Tensor, Tensor]]):
    def __init__(self, **kwargs: Unpack[BCEWithLogitsLossKwargs]) -> None:
        super().__init__()
        self.component = nn.BCEWithLogitsLoss(**kwargs)


class CrossEntropyLoss(TorchLossComp[[Tensor, Tensor]]):
    def __init__(self, **kwargs: Unpack[CrossEntropyLossKwargs]) -> None:
        super().__init__()
        self.component = nn.CrossEntropyLoss(**kwargs)

    def reporting_weight(self, labels: Tensor) -> float:
        criterion = cast(nn.CrossEntropyLoss, self.component)
        if labels.is_floating_point():
            class_axis = 0 if labels.ndim == 1 else 1
            return labels.numel() / labels.shape[class_axis]

        valid = labels != criterion.ignore_index
        if criterion.weight is None:
            return float(valid.sum().item())
        return float(criterion.weight[labels[valid]].sum().item())


_loss_comps: tuple[type[TorchLossComp], ...] = (
    MSELoss,
    L1Loss,
    SmoothL1Loss,
    HuberLoss,
    BCELoss,
    BCEWithLogitsLoss,
    CrossEntropyLoss,
)

loss_comp_map = ClassRegistry(
    "trainlib.backends.torch.components.loss",
    TorchLossComp,
    {camel_to_snake(cls.__name__): cls for cls in _loss_comps},
)
