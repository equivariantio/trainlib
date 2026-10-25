"""Specialized experiment workflows."""

from trainlib.experiments.train import TrainExperiment
from trainlib.experiments.regression import RegressionExperiment

__all__ = ["TrainExperiment", "RegressionExperiment", "experiment_map"]

from trainlib.registry import ClassRegistry
from trainlib.experiment import Experiment

experiment_map = ClassRegistry(
    "trainlib.experiments",
    Experiment,
    {
        "train": TrainExperiment,
        "regression": RegressionExperiment,
    },
)
