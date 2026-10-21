"""
Regression observations with dataset-level MSE, MAE and R² summaries.
"""

import torch
from torch import Tensor

from trainlib.measure import Measure
from trainlib.objective import SupervisedObjectiveData
from trainlib.channels.regression import RegressionObservation


class RegressionMeasure[D: SupervisedObjectiveData[Tensor, Tensor]](
    Measure[D, RegressionObservation]
):
    """
    Measure the first estimator output against supervised labels.

    Retains predictions for reporting and offline plots. For large datasets,
    supply a custom Measure/reducer using sufficient statistics instead.
    Optional inputs support domain plots without a custom observation class.
    """

    def __init__(self, *, capture_inputs: bool = False) -> None:
        super().__init__()
        self.capture_inputs = capture_inputs

    @torch.no_grad()
    def __call__(self, data: D) -> RegressionObservation:
        target = data["labels"]
        prediction = self.estimator(data)[0]
        if (
            target.shape != prediction.shape
            or target.ndim == 0
            or not len(target)
        ):
            raise ValueError(
                "Regression requires matching nonempty batch shapes"
            )

        return RegressionObservation(
            target=target.detach().cpu().reshape(len(target), -1).tolist(),
            prediction=prediction.detach()
            .cpu()
            .reshape(len(prediction), -1)
            .tolist(),
            inputs=(
                data["inputs"].detach().cpu().tolist()
                if self.capture_inputs
                else None
            ),
        )
