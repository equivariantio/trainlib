"""Ready-to-use performance measurements."""

from trainlib.measure import Measure
from trainlib.registry import ClassRegistry
from trainlib.measures.regression import RegressionMeasure

measure_map = ClassRegistry(
    "trainlib.measures",
    Measure,
    {"regression_measure": RegressionMeasure},
)
