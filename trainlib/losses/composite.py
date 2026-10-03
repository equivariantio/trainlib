from typing import Unpack
from collections.abc import Generator

from torch import Tensor

from trainlib.loss import Loss
from trainlib.objective import SupervisedObjectiveKwargs
from trainlib.utils.type import LossComp, LossKwargs


class CompositeLoss[Kw: SupervisedObjectiveKwargs[Tensor, Tensor]](Loss[Kw]):
    def __init__(
        self,
        loss_comp_tuple: tuple[type[LossComp], ...],
        loss_kwargs_tuple: tuple[LossKwargs, ...],
        weights: tuple[float, ...],
    ) -> None:
        super().__init__()

        self.weights = weights
        self.losses = tuple(
            loss_comp(**loss_kwargs)
            for (loss_comp, loss_kwargs) in zip(
                loss_comp_tuple, loss_kwargs_tuple, strict=True
            )
        )

    def __call__(self, **kwargs: Unpack[Kw]) -> Generator[Tensor]:
        output = self.estimator(**kwargs)[0]
        labels = kwargs["labels"]
        values = [
            w * loss(output, labels)
            for (w, loss) in zip(self.weights, self.losses, strict=True)
        ]

        yield sum(values)

    @property
    def components(self) -> tuple[LossComp, ...]:
        return self.losses
