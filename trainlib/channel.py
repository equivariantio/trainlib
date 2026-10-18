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


class ReducableChannel[V, E, R](Channel[V, E], metaclass=ABCMeta):
    """
    A channel with a supported reduction operation over collections of values.
    """

    @classmethod
    @abstractmethod
    def reduce(cls, values: Iterable[V]) -> R:
        """
        Reduce a collection of values.
        """
        ...


class ReportableChannel[V, E, R](ReducableChannel[V, E, R]):
    """
    A channel that supports labeled numeric report columns.

    Channels with a ``report()`` method must have a ``reduce()`` method (hence
    the direct inheritance of ``ReduceableChannel``). In total, a
    ``ReportableChannel`` must:

    - Know how to encode/decode a specific value type ``V``
    - Understand how to reduce a collection of ``V``-typed values to a ``R``
    - Be able to map a reduction ``R`` a labeled collection of numerical values
    """

    @classmethod
    def report(cls, reduction: R) -> Mapping[str, float]:
        """
        Map a reduction to labeled collection of numerical values.

        For example, given a collection of simple loss values collected (as
        records) across batches during training, the ``reduce`` operation might
        simply average these to produce a single reduced loss value. This
        method would then simply take that reduction (``R = float`` in this
        case) and pair it with an appropriate label, to be used for reporting,
        e.g., returning ``{"mse": reduction}``.
        
        By default, we simply return a dict with the channel name as its only
        key and attempt to cast the reduction to float (letting errors
        propagate if that ends up failing).

        Note that ``RecordProcessor`` uses this mapping to produce the numeric
        columns for outputs.

        Operational remark: there are a few possible approaches for returning
        worthwhile labeled reports. If call-site labels are needed, you can
        simply consider having ``V`` be a dict and hold labeled values in its
        record (so labels are part of records value data, and can then be used
        directly here). A report output can also infer labels from added
        objects (e.g., class names, known instance variables) if storing those
        objects directly as value data. Otherwise, completely static
        information can be used, e.g., like the default approach below, or like
        that seen with ``LossChannel``, which appends a numerical suffix to
        each term based on its order in the recorded sequence.
        """

        return {cls.name: cast(float, reduction)}
