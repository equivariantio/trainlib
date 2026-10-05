from typing import Unpack
from collections.abc import Generator

from torch import Tensor

from trainlib.objective import SupervisedObjectiveKwargs
from trainlib.utils.type import LossComp, LossKwargs
from trainlib.losses.simple import SupervisedLoss


class CompositeLoss[Kw: SupervisedObjectiveKwargs[Tensor, Tensor]](
    SupervisedLoss[Kw]
):
    def __init__(
        self,
        loss_comp_tuple: tuple[type[LossComp], ...],
        loss_kwargs_tuple: tuple[LossKwargs, ...],
        weights: tuple[float, ...],
    ) -> None:
        if not weights or len(weights) != len(loss_comp_tuple):
            raise ValueError(
                "Provide one weight per criterion and at least one criterion"
            )

        self.weights = weights
        losses = tuple(
            loss_comp(**loss_kwargs)
            for (loss_comp, loss_kwargs) in zip(
                loss_comp_tuple, loss_kwargs_tuple, strict=True
            )
        )

        if any(
            getattr(loss, "reduction", "mean") != "mean" for loss in losses
        ):
            raise ValueError("CompositeLoss expects mean-reduced components")

        super().__init__({str(i): loss for i, loss in enumerate(losses)})

    def __call__(self, **kwargs: Unpack[Kw]) -> Generator[Tensor]:
        output = self.estimator(**kwargs)[0]
        labels = kwargs["labels"]
        values = [
            w * loss(output, labels)
            for (w, loss) in zip(
                self.weights, self.modules.values(), strict=True
            )
        ]

        yield sum(values)

    # The default reporting contract is an example-weighted mean of this
    # composite scalar. Override reporting_statistics if component denominators
    # vary within/across batches (e.g., distinct token masks).
