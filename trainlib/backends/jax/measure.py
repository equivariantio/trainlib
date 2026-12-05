"""Regression observations from JAX arrays."""

import numpy as np
from jax import Array, device_get

from trainlib.objective import SupervisedObjectiveData
from trainlib.measures.regression import RegressionMeasure


class JaxRegressionMeasure[D: SupervisedObjectiveData[Array, Array]](
    RegressionMeasure[Array, D]
):
    def _as_array(self, value: Array) -> np.ndarray:
        return np.asarray(device_get(value))
