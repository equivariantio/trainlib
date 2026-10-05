"""Single-component loss flows specialized by objective input structure."""

from typing import Unpack
from collections.abc import Generator

from torch import Tensor

from trainlib.loss import Loss
from trainlib.type import LossKwargs
from trainlib.objective import (
    SupervisedObjectiveKwargs,
    UnsupervisedObjectiveKwargs,
)
from trainlib.utils.type import LossComp


class SimpleLoss[Kw: UnsupervisedObjectiveKwargs](Loss[Kw]):
    """
    A simple ``Loss`` wrapping an already constructed PyTorch loss.
    """

    def __init__(
        self,
        loss_comp: type[LossComp],
        loss_kwargs: LossKwargs
    ) -> None:
        super().__init__({"criterion": loss_comp(**loss_kwargs)})


class UnsupervisedLoss[Kw: UnsupervisedObjectiveKwargs[Tensor]](
    SimpleLoss[Kw]
):
    def __call__(self, **kwargs: Unpack[Kw]) -> Generator[Tensor, None, None]:
        output = self.estimator(**kwargs)[0]
        criterion = self.modules["criterion"]
        yield criterion(output)


class SupervisedLoss[Kw: SupervisedObjectiveKwargs[Tensor, Tensor]](
    UnsupervisedLoss[Kw]
):
    def __call__(self, **kwargs: Unpack[Kw]) -> Generator[Tensor, None, None]:
        output = self.estimator(**kwargs)[0]
        criterion = self.modules["criterion"]
        labels = kwargs["labels"]

        yield criterion(output, labels)
