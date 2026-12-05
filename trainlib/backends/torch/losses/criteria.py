"""Named single-criterion flows for the components.loss registry."""

from typing import cast, Literal

from torch import nn, Tensor

from trainlib.objective import SupervisedObjectiveData
from trainlib.backends.torch.estimator import SupervisedTorchEstimator
from trainlib.backends.torch.losses.simple import SupervisedTorchLoss

type Reduction = Literal["mean", "sum"]


def _check_reduction(reduction: str) -> None:
    if reduction not in {"mean", "sum"}:
        raise ValueError("Loss flows support reduction='mean' or 'sum'")


class CrossEntropyLoss[D: SupervisedObjectiveData[Tensor, Tensor]](
    SupervisedTorchLoss[SupervisedTorchEstimator[D], D]
):
    """Cross entropy loss.

    **Currently not to be used.**

    Class-index reporting excludes ignored targets and uses class weights.

    Probability-target reporting counts target positions, including the
    unbatched (C,) case. Class weights and label smoothing stay inside torch's
    numerator.
    """

    def __init__(
        self,
        *,
        weight: Tensor | None = None,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
        reduction: Reduction = "mean",
    ) -> None:
        _check_reduction(reduction)

        super().__init__(
            nn.CrossEntropyLoss,
            {
                "weight": weight,
                "ignore_index": ignore_index,
                "label_smoothing": label_smoothing,
                "reduction": reduction,
            },
        )

    def reporting_statistics(
        self,
        value: Tensor,
        term: int,
        data: D,
    ) -> tuple[float, float]:
        del term
        criterion = cast(nn.CrossEntropyLoss, self.modules["criterion"])
        _check_reduction(criterion.reduction)

        labels = data["labels"]
        if labels.is_floating_point():
            class_dim = 0 if labels.ndim == 1 else 1
            weight = float(labels.numel() / labels.shape[class_dim])
        else:
            valid = labels != criterion.ignore_index
            weight = (
                float(valid.sum().item())
                if criterion.weight is None
                else float(criterion.weight[labels[valid]].sum().item())
            )

        total = value.detach().item()

        return (
            total * weight if criterion.reduction == "mean" else total
        ), weight
