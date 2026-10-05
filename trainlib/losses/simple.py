"""Single-component loss flows specialized by objective input structure."""

from typing import Unpack
from collections.abc import Generator

from torch import Tensor

from trainlib.loss import Loss
from trainlib.objective import (
    ObjectiveKwargs,
    SupervisedObjectiveKwargs,
    UnsupervisedObjectiveKwargs,
)
from trainlib.utils.type import LossComp


class SimpleLoss[Kw: ObjectiveKwargs](Loss[Kw]):
    """A flow owning a single, already constructed torch criterion."""

    def __init__(self, loss_comp: LossComp) -> None:
        super().__init__({"criterion": loss_comp})


class UnsupervisedLoss[Kw: UnsupervisedObjectiveKwargs[Tensor]](
    SimpleLoss[Kw]
):
    def __call__(self, **kwargs: Unpack[Kw]) -> Generator[Tensor, None, None]:
        output = self.estimator(**kwargs)[0]
        criterion = self.modules["criterion"]
        yield criterion(output)

    def reporting_statistics(
        self, value: Tensor, **kwargs: Unpack[Kw]
    ) -> tuple[float, float]:
        """
        Default element-wise loss value standardization for reporting.

        This method returns a numerator and denominator term indicative of an
        aggregated loss value and a normalization factor, respectively. This is
        a separate preparation stage than the formally emitted loss values used
        for optimization. This allows us to independently recover a
        standardized notion of "average score" during model evaluation across
        batches without constraining the reduction strategy used by the loss
        flow itself.

        For instance, one could provide a loss component where
        ``MSELoss(reduction="sum")`` (which for the record does betray the
        notion of *mean* squared error, but it's allowed), but for the sake of
        reporting, we want the average loss. The sum aggregate can be used
        during optimization, and the proper average is a transform provided by
        this method for ``Trainer`` records.

        Note that the following implementation covers most PyTorch losses (of
        type ``LossComp``) that measure element-wise over batch examples;
        ``reduction=mean`` and ``reduction=sum`` imply transparent aggregations
        of loss terms with recoverable numerators and denominators. For other
        losses (e.g., ``nn.CrossEntropyLoss``), one has to further specialize
        this method given the class-weighted balancing that takes place during
        reduction.
        """

        inputs = kwargs["inputs"]
        weight = float(inputs.shape[0])

        reduction = getattr(self.modules["criterion"], "reduction", "mean")
        if reduction not in {"mean", "sum"}:
            raise ValueError(
                "Override reporting_statistics for this criterion reduction"
            )

        total = value.detach().item()
        if reduction == "mean":
            total * weight

        return total, weight


class SupervisedLoss[Kw: SupervisedObjectiveKwargs[Tensor, Tensor]](
    UnsupervisedLoss[Kw]
):
    """Generic supervised flow with example-mean reporting by default.

    Criterion-specific subclasses refine the reporting denominator. No torch
    criterion dispatch is performed here.
    """

    def __call__(self, **kwargs: Unpack[Kw]) -> Generator[Tensor, None, None]:
        output = self.estimator(**kwargs)[0]
        criterion = self.modules["criterion"]
        labels = kwargs["labels"]

        yield criterion(output, labels)
