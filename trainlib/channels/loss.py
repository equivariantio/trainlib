from collections.abc import Mapping, Iterable

from trainlib.channel import ReportableChannel

type V = tuple[tuple[float, float], ...]  # M-tuple of metric pairs
type R = tuple[float, ...]  # aggregated and normalized M-tuple


class LossChannel(ReportableChannel[V, V, R]):
    """
    Ordered loss statistics as (total, weight) pairs.

    This channel is primarily intended to support outputs from
    ``Loss.reporting_statistics()``, i.e., an aggregate loss term and
    normalization factor. ``encode``/``decode`` is identity
    passthrough, ``reduce`` first aggregates the terms and then applies
    normalization, and ``report`` recovers ordered numerical loss suffixes
    "loss_<i>" (previously explicitly named in the train loop).
    """

    name = "loss"

    @classmethod
    def reduce(cls, values: Iterable[V]) -> R:
        """
        Combine sufficient statistics separately for each named quantity.
        """

        it = iter(values)
        first = next(it, ())
        acc = [[float(a), float(b)] for a, b in first]

        for value in it:
            for s, (a, b) in zip(acc, value, strict=True):
                s[0] += a
                s[1] += b

        return tuple(a / b for a, b in acc)

    @classmethod
    def report(cls, reduction: R) -> Mapping[str, float]:
        """
        Report an already named metric mapping unchanged.
        """

        return {f"loss_{i}": term for i, term in enumerate(reduction)}
