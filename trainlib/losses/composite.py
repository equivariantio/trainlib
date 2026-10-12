from collections.abc import Generator

from torch import Tensor

from trainlib.objective import SupervisedObjectiveData
from trainlib.utils.type import LossComp, LossKwargs
from trainlib.losses.simple import SupervisedLoss


class CompositeLoss[D: SupervisedObjectiveData[Tensor, Tensor]](
    SupervisedLoss[D]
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

    def __call__(self, data: D) -> Generator[Tensor]:
        output = self.estimator(data)[0]
        labels = data["labels"]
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
