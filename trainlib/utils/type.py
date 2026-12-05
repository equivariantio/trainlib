from typing import Any, TypedDict
from collections.abc import Sequence

import numpy as np
from domainlib.dataset import BatchedDataset

# need b/c matplotlib axes are insanely stupid
type AxesArray = np.ndarray[tuple[int, int], np.dtype[np.object_]]


class SplitKwargs(TypedDict, total=False):
    dataset: BatchedDataset | None
    by_attr: str | list[str | None] | None
    shuffle_strata: bool


class BalanceKwargs(TypedDict, total=False):
    by_attr: str | list[str | None] | None
    split_min_sizes: list[int] | None
    split_max_sizes: list[int] | None
    shuffle_strata: bool


class SubplotsKwargs(TypedDict, total=False):
    sharex: bool | str
    sharey: bool | str
    squeeze: bool
    width_ratios: Sequence[float]
    height_ratios: Sequence[float]
    subplot_kw: dict[str, Any]
    gridspec_kw: dict[str, Any]
    figsize: tuple[float, float]
    dpi: float
    layout: str
    constrained_layout: bool
