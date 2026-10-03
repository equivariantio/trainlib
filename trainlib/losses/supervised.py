from typing import Unpack
from collections.abc import Generator

from torch import Tensor

from trainlib.loss import Loss
from trainlib.objective import SupervisedObjectiveKwargs
from trainlib.utils.type import LossComp, LossKwargs


class SupervisedLoss[Kw: SupervisedObjectiveKwargs[Tensor, Tensor]](Loss[Kw]):
    def __init__(
        self,
        loss_comp: type[LossComp],
        loss_kwargs: LossKwargs,
    ) -> None:
        super().__init__()
        self.loss = loss_comp(**loss_kwargs)

    def __call__(self, **kwargs: Unpack[Kw]) -> Generator[Tensor]:
        output = self.estimator(**kwargs)[0]

        # we know labels are provided with SupervisedLossKwargs
        labels = kwargs["labels"]

        yield self.loss(output, labels)

    @property
    def components(self) -> tuple[LossComp, ...]:
        return (self.loss,)
