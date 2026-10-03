from trainlib.objective import (
    SupervisedObjectiveKwargs,
    UnsupervisedObjectiveKwargs,
)
from trainlib.dataloader import DataLoader


class UnsupervisedDataLoader[I](
    DataLoader[tuple[I], UnsupervisedObjectiveKwargs[I]]
):
    def batch_to_objective(
        self, batch_data: tuple[I]
    ) -> UnsupervisedObjectiveKwargs[I]:
        return UnsupervisedObjectiveKwargs(
            inputs=batch_data[0],
        )


class SupervisedDataLoader[I, L](
    DataLoader[tuple[I, L], SupervisedObjectiveKwargs[I, L]]
):
    def batch_to_objective(
        self, batch_data: tuple[I, L]
    ) -> SupervisedObjectiveKwargs[I, L]:
        return SupervisedObjectiveKwargs[I, L](
            inputs=batch_data[0],
            labels=batch_data[1],
        )
