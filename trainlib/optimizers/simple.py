from itertools import chain

from trainlib.objective import ObjectiveData
from trainlib.optimizer import Optimizer
from trainlib.utils.type import OptimizerComp, OptimizerKwargs


class SimpleOptimizer[D: ObjectiveData](Optimizer[D]):
    """
    Simple Optimizer base class.

    "Simple" here means a single PyTorch optimizer is used and is attached to
    all learnable parameters of the bound estimator and optional loss. Any
    shared parameters between estimator/loss are checked for and only added
    once. Losses with only fixed buffers (no learnable params) will simply have
    no effect.
    """

    def __init__(
        self,
        optimizer_comp: type[OptimizerComp],
        optimizer_kwargs: OptimizerKwargs,
        *,
        max_grad_norm: float | None = None,
    ) -> None:
        super().__init__(max_grad_norm=max_grad_norm)
        self.optimizer_comp = optimizer_comp
        self.optimizer_kwargs = optimizer_kwargs

    def build_components(self) -> tuple[OptimizerComp, ...]:
        loss_parameters = ()
        if self._loss is not None:
            loss_parameters = self.loss.modules.parameters()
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
