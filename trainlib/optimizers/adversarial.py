from trainlib.optimizer import Optimizer
from trainlib.utils.type import OptimizerComp, OptimizerKwargs
from trainlib.estimators.adversarial import (
    AdversarialEstimator,
    AdversarialEstimatorKwargs,
)


class AdversarialOptimizer[Kw: AdversarialEstimatorKwargs](Optimizer[Kw]):
    def __init__(
        self,
        optimizer: type[OptimizerComp],
        optimizer_kwargs: OptimizerKwargs,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.optimizer_comp = optimizer
        self.optimizer_kwargs = dict(optimizer_kwargs)

    def build_components(self) -> tuple[OptimizerComp, ...]:
        return (
            self._prepare_optimizer(self.optimizer_comp, self.optimizer_kwargs),
        )
