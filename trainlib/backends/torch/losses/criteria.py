"""Named single-criterion PyTorch loss strategies."""

from typing import Literal

from torch import Tensor

from trainlib.objective import SupervisedObjectiveData
from trainlib.backends.torch.estimator import SupervisedTorchEstimator
from trainlib.backends.torch.losses.simple import SupervisedTorchLoss
from trainlib.backends.torch.components.loss import (
    CrossEntropyLoss as CrossEntropyLossComp,
)
from trainlib.backends.torch.components.loss import (
    CrossEntropyLossKwargs,
)

type Reduction = Literal["mean", "sum"]


def _check_reduction(reduction: str) -> None:
    if reduction not in {"mean", "sum"}:
        raise ValueError("Loss flows support reduction='mean' or 'sum'")


class CrossEntropyLoss[D: SupervisedObjectiveData[Tensor, Tensor]](
    SupervisedTorchLoss[D, SupervisedTorchEstimator[D]]
):
    """Cross entropy loss.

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

        loss_kwargs: CrossEntropyLossKwargs = {
            "weight": weight,
            "ignore_index": ignore_index,
            "label_smoothing": label_smoothing,
            "reduction": reduction,
        }
        super().__init__(CrossEntropyLossComp, loss_kwargs)
