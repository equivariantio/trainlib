"""Single-component loss flows specialized by objective input structure."""

from collections.abc import Generator

from torch import Tensor

from trainlib.loss import Loss
from trainlib.objective import (
    SupervisedObjectiveData,
    UnsupervisedObjectiveData,
)
from trainlib.utils.type import LossComp, LossKwargs


class SimpleLoss[D: UnsupervisedObjectiveData](Loss[D]):
    """Simple ``Loss`` constructing a PyTorch criterion.

    This is just a simple passthrough wrapper than instantiates a ``torch``
    loss component when provided its class and kwargs directly.
    """

    def __init__(
        self, loss_comp: type[LossComp], loss_kwargs: LossKwargs
    ) -> None:
        super().__init__({"criterion": loss_comp(**loss_kwargs)})


class UnsupervisedLoss[D: UnsupervisedObjectiveData[Tensor]](SimpleLoss[D]):
    def __call__(self, data: D) -> Generator[Tensor, None, None]:
        output = self.estimator(data)[0]
        criterion = self.modules["criterion"]
        yield criterion(output)

    def reporting_statistics(
        self, value: Tensor, term: int, data: D
    ) -> tuple[float, float]:
        """Unsupervised loss value standardization for reporting.

        Note that this default implementation is built around the assumption
        that loss components operate element-wise on *one produced scalar* for
        each input example. If the incoming ``inputs`` batch is shaped ``[B,
        *D i.e., having ``B`` multi-dim tensors of shape ``*D``, it is assumed
        that the underlying estimator maps to a scalar value from each ``*D``
        shaped input.

        If the estimator maps ``*D``-shaped inputs to some arbitrary
        dimensional vectors ``J``, a loss component's reduction strategy will
        obscure that size. A loss component could be explicitly required to set
        ``reduction=None``, but this is a specialization that should be handled
        in inheriting classes.

        Parameters:
            value: raw yielded loss tensor
            term: integer order of the yielded loss term (e.g., if the
                ``Loss`` generator yields 3 terms and ``value`` is the 2nd
                yielded value, we should have ``term=1``). This allows
                tailoring specific reporting stats if individually yielded
                loss terms have varying reduction strategies.
        """
        # simple losses yield only one term
        del term

        inputs = data["inputs"]
        weight = float(inputs.shape[0])

        reduction = getattr(self.modules["criterion"], "reduction", "mean")
        if reduction not in {"mean", "sum"}:
            raise ValueError(
                "Override reporting_statistics for this criterion reduction"
            )

        total = value.detach().item()
        if reduction == "mean":
            total = total * weight

        return total, weight


class SupervisedLoss[D: SupervisedObjectiveData[Tensor, Tensor]](
    UnsupervisedLoss[D]
):
    def __call__(self, data: D) -> Generator[Tensor, None, None]:
        output = self.estimator(data)[0]
        criterion = self.modules["criterion"]
        labels = data["labels"]

        yield criterion(output, labels)

    def reporting_statistics(
        self, value: Tensor, term: int, data: D
    ) -> tuple[float, float]:
        """Supervised loss reporting statistics.

        Note: this default implementation is built around an assumption that
        loss components operate element-wise.

        With element-wise comparisons, the number of label items governs the
        total terms involved in any loss component reduction strategy. This
        informs the default ``weight`` using ``labels.numel()``.

        Parameters:
            value: raw yielded loss tensor
            term: integer order of the yielded loss term (e.g., if the
                ``Loss`` generator yields 3 terms and ``value`` is the 2nd
                yielded value, we should have ``term=1``). This allows
                tailoring specific reporting stats if individually yielded
                loss terms have varying reduction strategies.
        """
        # simple losses yield only one term
        del term

        labels = data["labels"]
        weight = float(labels.numel())

        reduction = getattr(self.modules["criterion"], "reduction", "mean")
        if reduction not in {"mean", "sum"}:
            raise ValueError(
                "Override reporting_statistics for this criterion reduction"
            )

        total = value.detach().item()
        if reduction == "mean":
            total = total * weight

        return total, weight
