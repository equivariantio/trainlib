"""
Records for measurements observed during a training session.

The key observation is ideally a stable snapshot, e.g., with tensors detached
or other mutable state copied as needed before recording.
"""

from math import fsum, isfinite
from typing import Any, overload
from dataclasses import dataclass
from collections.abc import Callable, Iterable, Iterator


@dataclass(frozen=True, eq=False)
class Record[O]:
    """
    Ordered training record.
    """

    session: str
    group: str
    epoch: int
    batch: int | None
    observation: O


@dataclass(frozen=True, eq=False)
class ScalarRecord(Record[float]):
    """A named scalar event, eligible for scalar summaries and plots."""

    name: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if (
            not isfinite(self.observation)
            or not isfinite(self.weight)
            or self.weight <= 0
        ):
            raise ValueError(
                "Scalar records require finite values and positive finite weights"
            )


class RecordIndex[R: Record]:
    """Ordered record storage with lightweight, non-mutating query views.

    Selection, grouping and slicing return snapshot indexes sharing record
    references. Adding to a view never changes its source. Queries scan the
    collection; no secondary indexes or payload hashing are required.
    """

    _fields = frozenset({"session", "group", "epoch", "batch"})

    def __init__(self, records: Iterable[R] = ()) -> None:
        self._records = list(records)

    def add(self, record: R) -> None:
        self._records.append(record)

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[R]:
        return iter(self._records)

    @overload
    def __getitem__(self, key: int) -> R: ...

    @overload
    def __getitem__(self, key: slice) -> "RecordIndex[R]": ...

    def __getitem__(self, key: int | slice) -> R | "RecordIndex[R]":
        if isinstance(key, slice):
            return RecordIndex(self._records[key])
        return self._records[key]

    def select(self, **fields: Any) -> "RecordIndex[R]":
        """Match metadata exactly; omitted fields are unrestricted.

        In particular, batch=None selects epoch-level events.
        """
        unknown = fields.keys() - self._fields
        if unknown:
            raise ValueError(f"Unknown record fields: {sorted(unknown)}")
        return self.where(
            lambda r: all(getattr(r, k) == v for k, v in fields.items())
        )

    def where(self, predicate: Callable[[R], bool]) -> "RecordIndex[R]":
        return RecordIndex(r for r in self if predicate(r))

    def group_by(
        self, *fields: str
    ) -> dict[tuple[Any, ...], "RecordIndex[R]"]:
        """Group on metadata, preserving first-seen group and record order."""
        if not fields or set(fields) - self._fields:
            raise ValueError(
                "Provide one or more valid record metadata fields"
            )
        groups: dict[tuple[Any, ...], RecordIndex[R]] = {}
        for record in self:
            key = tuple(getattr(record, field) for field in fields)
            if key not in groups:
                groups[key] = RecordIndex()
            groups[key].add(record)
        return groups

    def scalars(self, name: str | None = None) -> "RecordIndex[ScalarRecord]":
        """Select explicitly tagged scalars; do not interpret other payloads."""
        return RecordIndex(
            r
            for r in self
            if isinstance(r, ScalarRecord) and (name is None or r.name == name)
        )

    def scalar_events(
        self,
    ) -> dict[str, dict[str, dict[str, dict[int, list[float]]]]]:
        """Derive session/group/name/epoch lists for existing scalar consumers.

        This is a fresh presentation view, not a separately maintained log.
        No aggregation is performed here.
        """
        result = {}
        for r in self.scalars():
            (
                result.setdefault(r.session, {})
                .setdefault(r.group, {})
                .setdefault(r.name, {})
                .setdefault(r.epoch, [])
                .append(r.observation)
            )
        return result

    def scalar_means(
        self,
    ) -> dict[str, dict[str, dict[str, dict[int, float]]]]:
        """Weighted means, using each scalar record's reduction denominator."""
        groups = {}
        for r in self.scalars():
            groups.setdefault(
                (r.session, r.group, r.name, r.epoch), []
            ).append(r)
        result = {}
        for (session, group, name, epoch), records in groups.items():
            mean = fsum(r.observation * r.weight for r in records) / fsum(
                r.weight for r in records
            )
            result.setdefault(session, {}).setdefault(group, {}).setdefault(
                name, {}
            )[epoch] = mean
        return result


class RecordProcessor[O]:
    """Hold a live index reference, without owning records or output resources.

    Pass an index selected with RecordIndex.select/where for a filtered snapshot.
    Workflow subclasses may interpret O; the default scalar view only processes
    explicitly tagged ScalarRecords and preserves their aggregation weights.
    """

    def __init__(self, record_index: RecordIndex[Record[O] | ScalarRecord]) -> None:
        self.record_index = record_index

    @property
    def records(self) -> tuple[Record[O] | ScalarRecord, ...]:
        return tuple(self.record_index)

    def scalar_groups(
        self, session: str | None = None,
    ) -> dict[str, dict[str, dict[int, float]]]:
        """Weighted group/metric/epoch means for one session.

        Default to the last recorded scalar's session. Empty histories yield no
        groups; an explicit unknown session raises KeyError. Observation-only
        sessions are valid and yield no scalar groups.
        """
        if session is None:
            scalars = self.record_index.scalars()
            if not len(scalars):
                return {}
            session = scalars[-1].session
        selected = self.record_index.select(session=session)
        if not len(selected):
            raise KeyError(session)
        return selected.scalar_means().get(session, {})
