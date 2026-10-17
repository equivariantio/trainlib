from math import fsum
from collections.abc import Mapping, Iterable

from trainlib.channel import ReportableChannel

type V = float
type R = float


class DurationChannel(ReportableChannel[V, V, R]):
    """
    Elapsed epoch durations, summed over selected records.
    """

    name = "epoch_duration"

    @classmethod
    def reduce(cls, values: Iterable[V]) -> R:
        return fsum(values)

    @classmethod
    def report(cls, reduction: R) -> Mapping[str, float]:
        return {"epoch_duration": reduction}
