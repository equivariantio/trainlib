"""Live prediction plots for JAX trainers."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING
from contextlib import contextmanager
from collections.abc import Callable, Generator

import jax
import jax.numpy as jnp
from flax import nnx
from numpy.typing import ArrayLike

from trainlib.plotter import Plotter, PlotArray, PredictionBatch
from trainlib.objective import ObjectiveData

if TYPE_CHECKING:
    from trainlib.trainer import Trainer


class JaxPlotter[D: ObjectiveData, O](Plotter[D, O]):
    """Collect host arrays using a copy of the estimator's NNX graph."""

    @staticmethod
    def _as_array(value: ArrayLike) -> PlotArray:
        if isinstance(value, jax.Array):
            if value.dtype == jnp.bfloat16:
                value = value.astype(jnp.float32)
            value = jax.device_get(value)
        return Plotter._as_array(value)

    @contextmanager
    def _prediction_session(
        self,
        trainer: Trainer[D, Any, Any, Any, O, Any],
        kw_to_actual: Callable[[D], ArrayLike],
    ) -> Generator[PredictionBatch[D]]:
        from trainlib.backends.jax.trainer import JaxTrainer

        if not isinstance(trainer, JaxTrainer):
            raise TypeError("JaxPlotter live inference requires JaxTrainer")

        estimator = nnx.clone(trainer.estimator)
        estimator.eval()

        def predict(batch: D) -> tuple[PlotArray, PlotArray]:
            data = trainer._prepare_batch(batch)
            target = self._as_array(kw_to_actual(data))
            prediction = self._as_array(estimator(data)[0])
            return target, prediction

        with jax.default_device(trainer._device):
            yield predict
