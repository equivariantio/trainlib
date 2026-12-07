from abc import abstractmethod
from typing import cast, Self, Unpack
from collections.abc import Mapping

from torch import nn, Tensor

from trainlib.loss import Loss, LossComp, LossKwargs
from trainlib.objective import (
    ObjectiveData,
)
from trainlib.backends.torch.estimator import TorchEstimator


class TorchLossKwargs(LossKwargs, total=False):
    """Common options for a PyTorch criterion."""


class TorchLossComp[**P](nn.Module, LossComp[P, Tensor]):
    """Wrap a native criterion and register it as a child module."""

    component: nn.Module

    @abstractmethod
    def __init__(self, **kwargs: Unpack[TorchLossKwargs]) -> None:
        """Initialize module state before registering the native criterion."""
        super().__init__()

    @property
    def reduction(self) -> str:
        """Return the reduction used by the criterion."""
        return getattr(self.component, "reduction", "mean")

    def reporting_weight(self, labels: Tensor) -> float:
        """Return the supervised mean's denominator."""
        return float(labels.numel())

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Tensor:
        return cast(Tensor, super().__call__(*args, **kwargs))

    def forward(self, *args: P.args, **kwargs: P.kwargs) -> Tensor:
        """Evaluate the registered criterion."""
        return cast(Tensor, self.component(*args, **kwargs))


class TorchLoss[D: ObjectiveData, E: TorchEstimator](Loss[D, E, Tensor]):
    """Loss strategy with optional managed PyTorch components.

    Register criterion modules here to include their parameters and buffers
    in device placement, mode changes, and Trainer checkpoints.
    """

    def __init__(
        self, module_map: Mapping[str, TorchLossComp] | None = None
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
        """Set training mode."""
        self.modules.train(mode)
        return self

    def eval(self) -> Self:
        """Set evaluation mode."""
        return self.train(False)
