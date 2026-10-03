from trainlib.optimizer import Optimizer
from trainlib.utils.type import OptimizerComp, OptimizerKwargs
from trainlib.estimators.adversarial import (
    AdversarialEstimator,
    AdversarialEstimatorKwargs,
)


class AdversarialOptimizer[Kw: AdversarialEstimatorKwargs](Optimizer[Kw]):
    def __init__(
        self,
        estimator: AdversarialEstimator[Kw],
        optimizer: type[OptimizerComp],
        optimizer_kwargs: OptimizerKwargs,
        **kwargs,
    ) -> None:
        super().__init__(estimator, **kwargs)

        # self.optimizer = optimizer
        # self.optimizer_kwargs = optimizer_kwargs

        self.optimizer = optimizer(
            self.estimator.parameters(),
            **optimizer_kwargs,
        )

    @property
    def components(self) -> tuple[OptimizerComp, ...]:
        return (self.optimizer,)
