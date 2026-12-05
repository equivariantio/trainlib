"""Regression observations with dataset-level MSE, MAE and R² summaries."""

import numpy as np

from trainlib.measure import Measure
from trainlib.estimator import Estimator
from trainlib.objective import SupervisedObjectiveData
from trainlib.channels.regression import RegressionObservation


class RegressionMeasure[A, D: SupervisedObjectiveData](
    Measure[Estimator[D, A], D, RegressionObservation, []]
):
    """Measure the first estimator output against supervised labels.

    Retains predictions for reporting and offline plots. For large datasets,
    supply a custom Measure/reducer using sufficient statistics instead.
    Optional inputs support domain plots without a custom observation class.
    """

    def __init__(self, *, capture_inputs: bool = False) -> None:
        super().__init__()
        self.capture_inputs = capture_inputs

    def __call__(
        self, estimator: Estimator[D, A], data: D, /
    ) -> RegressionObservation:
        target = self._as_array(data["labels"])
        prediction = self._as_array(self._predict(estimator, data))
        if (
            target.shape != prediction.shape
            or target.ndim == 0
            or not len(target)
        ):
            raise ValueError(
                "Regression requires matching nonempty batch shapes"
            )

        return RegressionObservation(
            target=target.reshape(len(target), -1).tolist(),
            prediction=prediction.reshape(len(prediction), -1).tolist(),
            inputs=(
                self._as_array(data["inputs"]).tolist()
                if self.capture_inputs
                else None
            ),
        )

    def _predict(self, estimator: Estimator[D, A], data: D) -> A:
        return estimator(data)[0]

    def _as_array(self, value: A) -> np.ndarray:
        """Convert a batch field into a host array for the observation."""
        return np.asarray(value)
