from torch import Tensor

from trainlib.loss import Apply
from trainlib.objective import SupervisedObjectiveData
from trainlib.backends.torch.loss import (
    TorchLoss,
    TorchLossComp,
    TorchLossKwargs,
)
from trainlib.backends.torch.estimator import SupervisedTorchEstimator


class CompositeLoss[D: SupervisedObjectiveData[Tensor, Tensor]](
    TorchLoss[D, SupervisedTorchEstimator[D]]
):
    def __init__(
        self,
        loss_comp_tuple: tuple[type[TorchLossComp], ...],
        loss_kwargs_tuple: tuple[TorchLossKwargs, ...],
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

    def term(
        self, data: D, estimator: SupervisedTorchEstimator[D]
    ) -> tuple[Tensor]:
        output = estimator(data)[0]
        labels = data["labels"]
        values = [
            w * loss(output, labels)
            for (w, loss) in zip(
                self.weights, self.modules.values(), strict=True
            )
        ]

        return (sum(values[1:], values[0]),)

    def flow(
        self, apply: Apply[D, SupervisedTorchEstimator[D], Tensor]
    ) -> None:
        apply(self.term)

    def reporting_statistics(
        self, data: D, value: Tensor, term: int
    ) -> tuple[float, float]:
        """Weight the mean loss by the number of examples in the batch.

        Override when component denominators vary across batches independently
        of the number of examples, as with token masks.
        """
        weight = float(data["labels"].shape[0])
        return value.detach().item() * weight, weight
