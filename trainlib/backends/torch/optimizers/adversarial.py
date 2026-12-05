from torch import Tensor
from torch.optim import Optimizer as TorchOptimizerComp

from trainlib.objective import SupervisedObjectiveData
from trainlib.backends.torch.estimator import (
    TorchEstimator,
    AdversarialTorchEstimator,
)
from trainlib.backends.torch.optimizer import (
    TorchOptimizer,
    TorchOptimizerKwargs,
)


class AdversarialOptimizer[D: SupervisedObjectiveData[Tensor, Tensor]](
    TorchOptimizer[AdversarialTorchEstimator[D], D]
):
    def __init__(
        self,
        optimizer_a_comp: type[TorchOptimizerComp],
        optimizer_b_comp: type[TorchOptimizerComp],
        optimizer_a_kwargs: TorchOptimizerKwargs,
        optimizer_b_kwargs: TorchOptimizerKwargs,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.optimizer_a_comp = optimizer_a_comp
        self.optimizer_b_comp = optimizer_b_comp
        self.optimizer_a_kwargs = optimizer_a_kwargs
        self.optimizer_b_kwargs = optimizer_b_kwargs

    def build_components(self) -> tuple[TorchOptimizerComp, ...]:
        left, right = self.estimator.estimator_a, self.estimator.estimator_b
        if not isinstance(left, TorchEstimator) or not isinstance(
            right, TorchEstimator
        ):
            raise TypeError(
                "Both adversarial estimators must be TorchEstimators"
            )

        optimizer_a = self._prepare_optimizer(
            left.parameters(),
            self.optimizer_a_comp,
            **self.optimizer_a_kwargs,
        )
        optimizer_b = self._prepare_optimizer(
            right.parameters(),
            self.optimizer_b_comp,
            **self.optimizer_b_kwargs,
        )

        return (optimizer_a, optimizer_b)
