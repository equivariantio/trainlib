from __future__ import annotations

from abc import ABCMeta, abstractmethod
from typing import cast
from collections.abc import Mapping, Iterable


class Channel[V, E]:
    """
    Processing equipment for a category of training events.

    Channels organize what gets recorded to a ``RecordIndex`` and how that
    class of record should be processed/reduced/printed/etc.
    Pass concrete classes directly; names and processing rules remain fixed.
    """

    name: str

    @classmethod
    def encode(cls, value: V) -> E:
        return cast(E, value)

    @classmethod
    def decode(cls, encoded: E) -> V:
        return cast(V, encoded)


class ReportableChannel[V, E, R](Channel[V, E], metaclass=ABCMeta):
    """
    A channel that reduces observations and exposes numeric report columns.
    """

    @classmethod
    @abstractmethod
    def reduce(cls, values: Iterable[V]) -> R:
        """
        Reduce a collection of values.
        """
        ...

    @classmethod
    @abstractmethod
    def report(cls, reduction: R) -> Mapping[str, float]:
        """
        If ``report()`` is defined, ``reduce()`` needs to also be provided.
        RecordProcessor uses this mapping as the numeric columns for outputs.
        """
        ...
