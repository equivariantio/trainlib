"""Single-stage optimizers for torch estimators."""

from itertools import chain

from torch.optim import Optimizer as TorchOptimizerComp

from trainlib.objective import ObjectiveData
from trainlib.backends.torch.loss import TorchLoss
from trainlib.backends.torch.estimator import TorchEstimator
from trainlib.backends.torch.optimizer import (
    TorchOptimizer,
    TorchOptimizerKwargs,
)


class SimpleTorchOptimizer[D: ObjectiveData, E: TorchEstimator](
    TorchOptimizer[D, E]
):
    """Simple Optimizer base class.

    "Simple" here means a single PyTorch optimizer is used and is attached to
    all learnable parameters of the bound estimator and any registered
    parameters of a bound TorchLoss. Shared parameters are added only once.
    """

    def __init__(
        self,
        optimizer_comp: type[TorchOptimizerComp],
        optimizer_kwargs: TorchOptimizerKwargs,
        *,
        max_grad_norm: float | None = None,
    ) -> None:
        super().__init__(max_grad_norm=max_grad_norm)
        self.optimizer_comp = optimizer_comp
        self.optimizer_kwargs = optimizer_kwargs

    def build_components(self) -> tuple[TorchOptimizerComp]:
        loss = self._loss
        loss_parameters = (
            loss.modules.parameters() if isinstance(loss, TorchLoss) else ()
        )
        estimator_parameters = self.estimator.parameters()

        parameters = list(
            {
                id(p): p
                for p in chain(estimator_parameters, loss_parameters)
                if p.requires_grad
            }.values()
        )

        return (
            self._prepare_optimizer(
                parameters,
                self.optimizer_comp,
                **self.optimizer_kwargs,
            ),
        )
