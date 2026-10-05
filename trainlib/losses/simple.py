"""Single-component loss flows specialized by objective input structure."""

from typing import Unpack
from collections.abc import Generator

from torch import Tensor

from trainlib.loss import Loss
from trainlib.objective import (
    SupervisedObjectiveKwargs,
    UnsupervisedObjectiveKwargs,
)
from trainlib.utils.type import LossComp, LossKwargs


class SimpleLoss[Kw: UnsupervisedObjectiveKwargs](Loss[Kw]):
    """
    A simple ``Loss`` constructing a PyTorch criterion from its class and kwargs.
    """

    def __init__(
        self,
        loss_comp: type[LossComp],
        loss_kwargs: LossKwargs
    ) -> None:
        super().__init__({"criterion": loss_comp(**loss_kwargs)})


class UnsupervisedLoss[Kw: UnsupervisedObjectiveKwargs[Tensor]](
    SimpleLoss[Kw]
):
    def __call__(self, **kwargs: Unpack[Kw]) -> Generator[Tensor, None, None]:
        output = self.estimator(**kwargs)[0]
        criterion = self.modules["criterion"]
        yield criterion(output)

    def reporting_statistics(
        self, value: Tensor, term: int, **kwargs: Unpack[Kw]
    ) -> tuple[float, float]:
        """
        Unsupervised loss value standardization for reporting.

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

        inputs = kwargs["inputs"]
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


class SupervisedLoss[Kw: SupervisedObjectiveKwargs[Tensor, Tensor]](
    UnsupervisedLoss[Kw]
):
    def __call__(self, **kwargs: Unpack[Kw]) -> Generator[Tensor, None, None]:
        output = self.estimator(**kwargs)[0]
        criterion = self.modules["criterion"]
        labels = kwargs["labels"]

        yield criterion(output, labels)

    def reporting_statistics(
        self, value: Tensor, term: int, **kwargs: Unpack[Kw]
    ) -> tuple[float, float]:
        """
        This default implementation is built around an assumption that loss
        components operate element-wise.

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

        labels = kwargs["labels"]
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
