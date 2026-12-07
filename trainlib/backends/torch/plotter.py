"""Live prediction plots for Torch trainers."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING
from contextlib import contextmanager
from collections.abc import Callable, Generator

import torch
from numpy.typing import ArrayLike

from trainlib.plotter import Plotter, PlotArray, PredictionBatch
from trainlib.objective import ObjectiveData

if TYPE_CHECKING:
    from trainlib.trainer import Trainer


class TorchPlotter[D: ObjectiveData, O](Plotter[D, O]):
    """Collect host arrays from Torch predictions in evaluation mode."""

    @staticmethod
    def _as_array(value: ArrayLike) -> PlotArray:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            if value.dtype == torch.bfloat16:
                value = value.float()
            return value.numpy()
        return Plotter._as_array(value)

    @contextmanager
    def _prediction_session(
        self,
        trainer: Trainer[D, Any, Any, Any, O, Any],
        kw_to_actual: Callable[[D], ArrayLike],
    ) -> Generator[PredictionBatch[D]]:
        from trainlib.backends.torch.trainer import TorchTrainer

        if not isinstance(trainer, TorchTrainer):
            raise TypeError("Live Torch predictions require a TorchTrainer")

        estimator = trainer.estimator
        modes = [(module, module.training) for module in estimator.modules()]

        def predict(batch: D) -> tuple[PlotArray, PlotArray]:
            data = trainer._prepare_batch(batch)
            target = self._as_array(kw_to_actual(data))
            prediction = self._as_array(estimator(data)[0])
            return target, prediction

        try:
            estimator.eval()
            with torch.no_grad():
                yield predict
        finally:
            for module, training in modes:
                module.training = training
