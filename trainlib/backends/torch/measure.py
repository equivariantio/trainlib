"""Regression observations from Torch tensors."""

import numpy as np
import torch
from torch import Tensor

from trainlib.estimator import Estimator
from trainlib.objective import SupervisedObjectiveData
from trainlib.measures.regression import RegressionMeasure


class TorchRegressionMeasure[D: SupervisedObjectiveData[Tensor, Tensor]](
    RegressionMeasure[Tensor, D]
):
    @torch.no_grad()
    def _predict(self, estimator: Estimator[D, Tensor], data: D) -> Tensor:
        return super()._predict(estimator, data)

    def _as_array(self, value: Tensor) -> np.ndarray:
        host = value.detach().cpu()
        if host.dtype == torch.bfloat16:
            host = host.float()
        return host.numpy()
