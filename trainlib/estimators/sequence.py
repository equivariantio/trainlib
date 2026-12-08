"""Objective data for supervised sequence estimators."""

from typing import NotRequired

import numpy as np

from trainlib.objective import SupervisedObjectiveData


class SequenceObjectiveData[A](SupervisedObjectiveData[A, A]):
    """Batch-major sequences with an optional right-padding mask."""

    padding_mask: NotRequired[A]


def sinusoidal_position_encoding(length: int, width: int) -> np.ndarray:
    """Compute the fixed positional table shared by sequence encoders."""
    positions = np.arange(length, dtype=np.float32)[:, None]
    frequencies = np.exp(
        np.arange(0, width, 2, dtype=np.float32) * (-np.log(10000) / width)
    )
    angles = positions * frequencies
    encoding = np.empty((length, width), dtype=np.float32)
    encoding[:, 0::2] = np.sin(angles)
    encoding[:, 1::2] = np.cos(angles[:, : width // 2])
    return encoding


def temporal_receptive_field(kernel_size: int, dilation: int) -> int:
    """Return the number of time positions spanned by a dilated kernel."""
    if kernel_size < 1 or dilation < 1:
        raise ValueError("Kernel size and dilation must be positive")
    return (kernel_size - 1) * dilation + 1
