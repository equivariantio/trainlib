from trainlib.objective import ObjectiveKwargs
from trainlib.optimizer import Optimizer
from trainlib.utils.type import OptimizerComp, OptimizerKwargs


class SimpleOptimizer[Kw: ObjectiveKwargs](Optimizer[Kw]):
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
        return (
            self._prepare_optimizer(
                self.estimator.parameters(),
                self.optimizer_comp,
                **self.optimizer_kwargs,
            ),
        )
