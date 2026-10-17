from math import fsum
from collections.abc import Mapping, Iterable

from trainlib.channel import ReportableChannel

type Vo = tuple[float, float]  # metric pair (total, weight)
type V = Mapping[str, Vo]  # named metric pair
type R = dict[str, float]  # aggregated metric


class LossChannel(ReportableChannel[V, V, R]):
    """
    Named loss statistics as (total, weight) pairs.

    This channel is primarily intended to support outputs from
    ``Loss.reporting_statistics()``, i.e., an aggregate loss term and
    normalization factor. ``encode``/``decode``/``report`` is identity
    passthrough, while ``reduce`` first aggregates the terms before apply
    normalization.
    """

    name = "loss"

    @classmethod
    def reduce(cls, values: Iterable[V]) -> R:
        """
        Combine sufficient statistics separately for each named quantity.
        """

        named_totals, named_weights = {}, {}
        for value in values:
            for name, (total, weight) in value.items():
                named_totals.setdefault(name, []).append(total)
                named_weights.setdefault(name, []).append(weight)

        return {
            name: fsum(named_totals[name]) / fsum(named_weights[name])
            for name in named_totals
        }

    @classmethod
    def report(cls, reduction: R) -> Mapping[str, float]:
        """
        Report an already named metric mapping unchanged.
        """

        return reduction
