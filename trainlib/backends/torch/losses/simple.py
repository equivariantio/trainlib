"""Single-stage torch loss strategies."""

from torch import Tensor

from trainlib.objective import (
    SupervisedObjectiveData,
    UnsupervisedObjectiveData,
)
from trainlib.losses.simple import (
    SimpleLoss,
    SupervisedLoss,
    UnsupervisedLoss,
)
from trainlib.backends.torch.loss import (
    TorchLoss,
    TorchLossComp,
    TorchLossKwargs,
)
from trainlib.backends.torch.estimator import (
    TorchEstimator,
    SupervisedTorchEstimator,
    UnsupervisedTorchEstimator,
)


class SimpleTorchLoss[D: UnsupervisedObjectiveData[Tensor], E: TorchEstimator](
    SimpleLoss[D, E, Tensor], TorchLoss[D, E]
):
    """Simple ``Loss`` constructing a PyTorch criterion.

    This is a simple passthrough wrapper than instantiates a ``torch`` loss
    component when provided its class and kwargs directly.

    Note the MRO for this class: ``SimpleLoss``'s constructor reference to
    ``super().__init__()`` will invoke ``TorchLoss``'s constructor in this
    declared (diamond) multi-inheritance. This means the immediate constructor
    pass-up will expect the plain ``criterion`` (in with the base
    ``SimpleLoss``), but the ``modules: nn.ModuleDict`` will be initialized
    (empty) and available after the chain completes.
    """

    def __init__(
        self, loss_comp: type[TorchLossComp], loss_kwargs: TorchLossKwargs
    ) -> None:
        criterion = loss_comp(**loss_kwargs)
        super().__init__(criterion=criterion)
        self.modules["criterion"] = criterion


class UnsupervisedTorchLoss[
    D: UnsupervisedObjectiveData[Tensor],
    E: UnsupervisedTorchEstimator,
](SimpleTorchLoss[D, E], UnsupervisedLoss[D, E, Tensor]):
    def reporting_statistics(
        self, data: D, value: Tensor, term: int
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

        reduction = getattr(self.criterion, "reduction", "mean")
        if reduction not in {"mean", "sum"}:
            raise ValueError(
                "Override reporting_statistics for this criterion reduction"
            )

        total = value.detach().item()
        if reduction == "mean":
            total = total * weight

        return total, weight


class SupervisedTorchLoss[
    D: SupervisedObjectiveData[Tensor, Tensor],
    E: SupervisedTorchEstimator,
](UnsupervisedTorchLoss[D, E], SupervisedLoss[D, E, Tensor]):
    def reporting_statistics(
        self, data: D, value: Tensor, term: int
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
        weight = (
            self.criterion.reporting_weight(labels)
            if isinstance(self.criterion, TorchLossComp)
            else float(labels.numel())
        )

        reduction = getattr(self.criterion, "reduction", "mean")
        if reduction not in {"mean", "sum"}:
            raise ValueError(
                "Override reporting_statistics for this criterion reduction"
            )

        total = value.detach().item()
        if reduction == "mean":
            total = total * weight

        return total, weight
