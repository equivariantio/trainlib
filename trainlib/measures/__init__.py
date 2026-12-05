"""Registered performance measurements."""

from trainlib.measure import Measure
from trainlib.registry import ClassRegistry
from trainlib.measures.regression import RegressionMeasure

measure_map: ClassRegistry[Measure] = ClassRegistry(
    "trainlib.measures",
    Measure,
    {"regression_measure": RegressionMeasure},
)
