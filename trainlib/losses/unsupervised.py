from typing import Unpack
from collections.abc import Generator

from torch import Tensor

from trainlib.estimator import Estimator, EstimatorKwargs
from trainlib.utils.type import LossComp


class SupervisedLoss[Kw: UnsupervisedEstimatorKwargs](Loss[Kw]):
    def __init__(
        self,
        estimator: UnsupervisedEstimator[Kw],
        loss_comp: type[LossComp],
        loss_kwargs: LossKwargs,
        **kwargs,
    ) -> None:
        super(estimator, **kwargs)

        # self.loss_comp = loss_comp
        # self.loss_kwargs = loss_kwargs

        self.loss = loss_comp(**loss_kwargs)

    def __call__(self, **kwargs: Unpack[Kw]) -> Generator[Tensor]:
        output = self.estimator(**kwargs)
        yield self.loss(output)

    @property
    def components(self) -> tuple[LossComp, ...]:
        return (self.loss,)
