"""
Regression experiment diagnostics from saved observations.
"""

from trainlib.plotters import RegressionPlotter
from trainlib.objective import ObjectiveData
from trainlib.experiments.train import TrainExperiment
from trainlib.channels.regression import RegressionObservation


class RegressionExperiment[D: ObjectiveData](
    TrainExperiment[D, RegressionObservation]
):
    """
    Add prediction diagnostics when RegressionChannel records are available.
    """

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("plotter", RegressionPlotter)
        super().__init__(*args, **kwargs)
