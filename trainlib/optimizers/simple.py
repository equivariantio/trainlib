from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveKwargs
from trainlib.optimizer import Optimizer
from trainlib.utils.type import OptimizerComp, OptimizerKwargs


class SimpleOptimizer[Kw: ObjectiveKwargs](Optimizer[Kw]):
    def __init__(
        self,
        estimator: Estimator[Kw],
        optimizer_comp: type[OptimizerComp],
        optimizer_kwargs: OptimizerKwargs,
        **kwargs,
    ) -> None:
        super().__init__(estimator, **kwargs)

        self.optimizer = self._prepare_optimizer(
            optimizer_comp, optimizer_kwargs
        )

    @property
    def components(self) -> tuple[OptimizerComp, ...]:
        return (self.optimizer,)
