from torch import Tensor

from trainlib.objective import (
    SupervisedObjectiveKwargs,
)
from trainlib.optimizer import Optimizer
from trainlib.utils.type import OptimizerComp, OptimizerKwargs


class AdversarialOptimizer[Kw: SupervisedObjectiveKwargs[Tensor, Tensor]](Optimizer[Kw]):
    def __init__(
        self,
        optimizer_a_comp: type[OptimizerComp],
        optimizer_b_comp: type[OptimizerComp],
        optimizer_a_kwargs: OptimizerKwargs,
        optimizer_b_kwargs: OptimizerKwargs,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.optimizer_a_comp = optimizer_a_comp
        self.optimizer_b_comp = optimizer_b_comp
        self.optimizer_a_kwargs = optimizer_a_kwargs
        self.optimizer_b_kwargs = optimizer_b_kwargs

    def build_components(self) -> tuple[OptimizerComp, ...]:
        optimizer_a = self._prepare_optimizer(
            self.estimator.estimator_a.parameters(),
            self.optimizer_a_comp,
            **self.optimizer_a_kwargs,
        )
        optimizer_b = self._prepare_optimizer(
            self.estimator.estimator_b.parameters(),
            self.optimizer_b_comp,
            **self.optimizer_b_kwargs,
        ),

        return (optimizer_a, optimizer_b)
