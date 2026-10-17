"""Regression observation codecs and dataset-level performance reports."""

from typing import Any
from dataclasses import asdict, dataclass
from collections.abc import Iterable, Mapping

import numpy as np

from trainlib.channel import ReportableChannel


@dataclass(frozen=True)
class RegressionObservation:
    """Detached JSON data; output dimensions are flattened per sample."""

    target: list[list[float]]
    prediction: list[list[float]]
    inputs: list[Any] | None = None


class RegressionChannel(
    ReportableChannel[RegressionObservation, dict[str, Any], dict[str, float]]
):
    """Regression observations reduced to MSE, MAE and R²."""

    name = "regression"

    @classmethod
    def encode(cls, value: RegressionObservation) -> dict[str, Any]:
        return asdict(value)

    @classmethod
    def decode(cls, value: dict[str, Any]) -> RegressionObservation:
        return RegressionObservation(**value)

    @classmethod
    def report(cls, value: dict[str, float]) -> Mapping[str, float]:
        return value

    @classmethod
    def prediction_pair(
        cls, observations: Iterable[RegressionObservation],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Join batches in sample order, preserving all output columns."""
        batches = list(observations)
        if not batches:
            raise ValueError("Cannot summarize empty regression observations")
        actual = np.concatenate([o.target for o in batches]).astype(
            np.float64
        )
        predicted = np.concatenate([o.prediction for o in batches]).astype(
            np.float64
        )
        if (
            actual.shape != predicted.shape
            or actual.ndim != 2
            or not actual.size
            or not np.isfinite(actual).all()
            or not np.isfinite(predicted).all()
        ):
            raise ValueError(
                "Regression observations require finite, matching sample/output arrays"
            )
        return actual, predicted

    @classmethod
    def reduce(
        cls, observations: Iterable[RegressionObservation],
    ) -> dict[str, float]:
        """MSE/MAE over all elements; R² over the complete dataset.

        R² is averaged uniformly over output columns, never over batches.
        A constant target column scores 1 for an exact prediction, otherwise 0.
        At least two samples are required for R².
        """
        actual, predicted = cls.prediction_pair(observations)
        if len(actual) < 2:
            raise ValueError("R² requires at least two samples")
        residual = predicted - actual
        sse = np.square(residual).sum(axis=0)
        sst = np.square(actual - actual.mean(axis=0)).sum(axis=0)
        r2 = np.zeros_like(sse)
        varying = sst > 0
        r2[varying] = 1 - sse[varying] / sst[varying]
        r2[~varying] = (sse[~varying] == 0).astype(float)
        return {
            "mse": float(np.square(residual).mean()),
            "mae": float(np.abs(residual).mean()),
            "r2": float(r2.mean()),
        }

