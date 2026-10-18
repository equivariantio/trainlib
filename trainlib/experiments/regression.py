"""Regression experiment diagnostics from saved observations."""

from pathlib import Path

from trainlib.record import RecordIndex
from trainlib.plotters import RegressionPlotter
from trainlib.objective import ObjectiveData
from trainlib.experiment import Experiment
from trainlib.channels.regression import RegressionObservation


class RegressionExperiment[D: ObjectiveData](
    Experiment[D, RegressionObservation]
):
    """
    Add prediction diagnostics when RegressionChannel records are available.
    """

    def write_run(
        self, records: RecordIndex, output: Path, *, plots: bool = True
    ) -> None:
        super().write_run(records, output, plots=plots)
        if plots:
            RegressionPlotter(records).write_predictions(output)
