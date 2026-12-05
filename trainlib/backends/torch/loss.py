from typing import Self
from collections.abc import Mapping

from torch import nn, Tensor
from torch.nn.modules.loss import _Loss as _TorchLossComp

from trainlib.loss import Loss, LossComp, LossKwargs
from trainlib.objective import (
    ObjectiveData,
)
from trainlib.backends.torch.estimator import TorchEstimator


class TorchLossKwargs(LossKwargs, total=False):
    weight: Tensor | None
    pos_weight: Tensor | None
    ignore_index: int
    label_smoothing: float
    beta: float
    delta: float


class TorchLossComp[**P](LossComp[Tensor, P], _TorchLossComp): ...


class TorchLoss[E: TorchEstimator, D: ObjectiveData](Loss[E, D, Tensor]):
    """Loss strategy with optional managed PyTorch components.

    Register criterion modules here to include their parameters and buffers
    in device placement, mode changes, and Trainer checkpoints.
    """

    def __init__(
        self, module_map: Mapping[str, nn.Module] | None = None
    ) -> None:
        super().__init__()
        self.modules = nn.ModuleDict(module_map)

    @property
    def training(self) -> bool:
        return self.modules.training

    def to(self, *args, **kwargs) -> Self:
        self.modules.to(*args, **kwargs)
        return self

    def train(self, mode: bool = True) -> Self:
        self.modules.train(mode)
        return self

    def eval(self) -> Self:
        return self.train(False)
