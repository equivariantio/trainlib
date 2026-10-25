"""Specialized plotting of recorded observations."""

from trainlib.plotter import Plotter
from trainlib.registry import ClassRegistry
from trainlib.plotters.regression import RegressionPlotter

plotter_map = ClassRegistry(
    "trainlib.plotters",
    Plotter,
    {
        "plotter": Plotter,
        "regression_plotter": RegressionPlotter,
    },
)

__all__ = ["RegressionPlotter", "plotter_map"]
