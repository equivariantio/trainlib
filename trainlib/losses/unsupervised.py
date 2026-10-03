from typing import Unpack
from collections.abc import Generator

from torch import Tensor

from trainlib.loss import Loss
from trainlib.objective import UnsupervisedObjectiveKwargs
from trainlib.utils.type import LossComp, LossKwargs


class UnsupervisedLoss[Kw: UnsupervisedObjectiveKwargs[Tensor]](Loss[Kw]):
    def __init__(
        self,
        loss_comp: type[LossComp],
        loss_kwargs: LossKwargs,
    ) -> None:
        super().__init__()
        self.loss = loss_comp(**loss_kwargs)

    def __call__(self, **kwargs: Unpack[Kw]) -> Generator[Tensor]:
        output = self.estimator(**kwargs)[0]

        yield self.loss(output)

    @property
    def components(self) -> tuple[LossComp, ...]:
        return (self.loss,)
