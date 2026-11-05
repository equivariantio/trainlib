"""Registered execution strategies for individual trials."""

from trainlib.run import Run
from trainlib.registry import ClassRegistry
from trainlib.runs.train import TrainRun

run_map = ClassRegistry("trainlib.runs", Run, {"train": TrainRun})
