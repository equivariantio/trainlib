from torch import Tensor

from trainlib.estimator import SupervisedKwargs
from trainlib.dataloader import EstimatorDataLoader


class SupervisedDataLoader(
    EstimatorDataLoader[tuple[Tensor, Tensor], SupervisedKwargs]
):
    def batch_to_est_kwargs(
        self,
        batch_data: tuple[Tensor, Tensor]
    ) -> SupervisedKwargs:
        return SupervisedKwargs(
            inputs=batch_data[0],
            labels=batch_data[1],
        )
