"""Native Torch batching with shared objective matching."""

from collections.abc import Sequence

from trainlib.objective import (
    SupervisedObjectiveData,
    UnsupervisedObjectiveData,
)
from trainlib.dataloaders.memory import supervised_batch, unsupervised_batch
from trainlib.backends.torch.dataloader import TorchDataLoader


class UnsupervisedTorchDataLoader[I](
    TorchDataLoader[Sequence[object], UnsupervisedObjectiveData[I]]
):
    def batch_to_objective(
        self, batch_data: Sequence[object]
    ) -> UnsupervisedObjectiveData[I]:
        return unsupervised_batch(batch_data)


class SupervisedTorchDataLoader[I, L](
    TorchDataLoader[Sequence[object], SupervisedObjectiveData[I, L]]
):
    def batch_to_objective(
        self, batch_data: Sequence[object]
    ) -> SupervisedObjectiveData[I, L]:
        return supervised_batch(batch_data)
