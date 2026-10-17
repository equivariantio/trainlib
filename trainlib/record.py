"""
Channel-based record keeping for training events.

Recorded observations are ideally stable object snapshots, e.g., with tensors
detached or other mutable state copied as needed before recording.
"""

from __future__ import annotations

from math import isfinite
from typing import Any, overload
from inspect import isabstract
from dataclasses import dataclass
from collections.abc import Callable, Iterable, Iterator

from trainlib.channel import Channel, ReportableChannel


@dataclass(frozen=True, eq=False)
class Record[V]:
    """
    Channel-specific record of event metadata.

    This is generic in a value type ``V`` to allow flexibility around
    stored ``Measure`` outputs when recording outputs from training sessions
    (see ``Trainer`` for specifics).
    """

    session: str
    group: str
    epoch: int
    batch: int | None
    channel: str
    value: V


class RecordIndex:
    """
    Record collection with access operations.

    Rather than simply collecting records in a plain set, a ``RecordIndex`` is
    meant to make them available in a flexible way without some present indexed
    order. Records are also associated with a particular channel, which broadly
    determines how that record type should be handled/interpreted/reduced/etc.
    """

    _fields = frozenset({"session", "group", "epoch", "batch", "channel"})

    def __init__(
        self,
        records: Iterable[Record[Any]] = (),
        channels: Iterable[type[Channel[Any, Any]]] = (),
    ) -> None:
        self._channels: dict[str, type[Channel[Any, Any]]] = {}
        self.register(*channels)
        self._records = list(records)

        # check coherency between provided channels and records
        for record in self._records:
            self.channel(record.channel)

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[Record[Any]]:
        return iter(self._records)

    @overload
    def __getitem__(self, key: int) -> Record[Any]: ...

    @overload
    def __getitem__(self, key: slice) -> RecordIndex: ...

    def __getitem__(self, key: int | slice) -> Record[Any] | RecordIndex:
        if isinstance(key, slice):
            return RecordIndex(self._records[key], channels=self.channels)

        return self._records[key]

    @property
    def channels(self) -> tuple[type[Channel[Any, Any]], ...]:
        return tuple(self._channels.values())

    def register(self, *channels: type[Channel[Any, Any]]) -> None:
        for channel in channels:
            if not isinstance(channel, type) or not issubclass(
                channel, Channel
            ):
                raise TypeError("Register Channel classes, not instances")
            if isabstract(channel):
                raise TypeError("Register concrete channel classes")
            if (
                not isinstance(getattr(channel, "name", None), str)
                or not channel.name
            ):
                raise ValueError("Channels require a nonempty name")
            existing = self._channels.get(channel.name)

            if existing is not None and existing is not channel:
                raise ValueError(
                    f"Conflicting channel definition: {channel.name}"
                )

            self._channels.setdefault(channel.name, channel)

    def channel(self, name: str) -> type[Channel[Any, Any]]:
        """
        Get a registered record channel by its name.
        """

        try:
            return self._channels[name]
        except KeyError as error:
            raise KeyError(f"Unregistered channel: {name}") from error

    def add[V](
        self,
        channel: type[Channel[V, Any]],
        value: V,
        *,
        session: str,
        group: str,
        epoch: int,
        batch: int | None = None,
    ) -> None:
        """
        Create and add a new record for the specified channel.
        """

        self.register(channel)
        self._records.append(
            Record(session, group, epoch, batch, channel.name, value)
        )

    def select(self, **fields: Any) -> RecordIndex:
        """
        Select records with matching metadata.

        Keyword arguments to this method can be any key-value pair expected of
        ``Records``. The ``channel`` attribute can be either its registered
        name or a genuine ``Channel`` class; in either case, the
        channel string name will retrieved.

        Note: ``batch=None`` selects epoch events.
        """

        # check provided fields against those of the records
        unknown = fields.keys() - self._fields
        if unknown:
            raise ValueError(f"Unknown record fields: {sorted(unknown)}")

        # resolve a channel class to its string name
        channel = fields.get("channel")
        if channel is not None and not isinstance(channel, str):
            if not isinstance(channel, type) or not issubclass(
                channel, Channel
            ):
                raise TypeError(
                    "Select a Channel class or its registered name"
                )
            if self.channel(channel.name) is not channel:
                raise ValueError(
                    f"Conflicting channel definition: {channel.name}"
                )
            fields["channel"] = channel.name

        return self.where(
            lambda r: all(getattr(r, k) == v for k, v in fields.items())
        )

    def where(self, predicate: Callable[[Record[Any]], bool]) -> RecordIndex:
        return RecordIndex(
            (r for r in self if predicate(r)), channels=self.channels
        )

    def group_by(self, *fields: str) -> dict[tuple[Any, ...], RecordIndex]:
        """Group metadata, preserving first-seen group and event order."""
        if not fields or set(fields) - self._fields:
            raise ValueError(
                "Provide one or more valid record metadata fields"
            )

        groups: dict[tuple[Any, ...], RecordIndex] = {}
        for record in self:
            key = tuple(getattr(record, field) for field in fields)
            if key not in groups:
                groups[key] = RecordIndex(channels=self.channels)
            groups[key]._records.append(record)

        return groups

    def values[V](
        self, channel: type[Channel[V, Any]], **fields: Any
    ) -> tuple[V, ...]:
        """
        Get values from a provided channel, optionally filtered by metadata.

        Note: this can be recovered by a simple select operation, but
        specifically factoring out the ``channel`` attribute is an attempt to
        provide a idiomatic API for grabbing record values from channels. For
        more general queries, just use ``select``.
        """

        if "channel" in fields:
            raise ValueError("Select the channel with the typed method arg")

        selected = self.select(channel=channel, **fields)

        return tuple(r.value for r in selected)

    def reduce[V, R](
        self, channel: type[ReportableChannel[V, Any, R]], **fields: Any
    ) -> R:
        """
        Apply reduction operation to records in a filtered channel.
        """

        if not isinstance(channel, type) or not issubclass(channel, Channel):
            raise TypeError("Reduce a registered ReportableChannel class")
        if not issubclass(channel, ReportableChannel):
            raise ValueError(f"Raw channel has no reducer: {channel.name}")

        values = self.values(channel, **fields)
        if not values:
            raise ValueError(f"Cannot reduce an empty channel: {channel.name}")

        return channel.reduce(values)

    def summaries(self, *fields: str) -> dict[tuple[Any, ...], dict[str, Any]]:
        """
        Reduce groups of records.

        This method performs a group-by on the provided fields, then factors
        out the channel from each. The channel-wise reduction operation is then
        performed on those channel factored group to yield a collection of
        summaries (indexed first by the group-by attributes, then by the
        channel name).
        """

        result = {}
        for key, group in self.group_by(*fields).items():
            reduced = {}
            for (name,), events in group.group_by("channel").items():
                channel = self.channel(name)
                if issubclass(channel, ReportableChannel):
                    reduced[name] = events.reduce(channel)
            if reduced:
                result[key] = reduced

        return result


class RecordProcessor:
    """
    Shared processing for tables/figures, using channel report adapters.
    """

    def __init__(self, record_index: RecordIndex) -> None:
        self.record_index = record_index

    @property
    def records(self) -> tuple[Record[Any], ...]:
        return tuple(self.record_index)

    def metric_groups(
        self,
        session: str | None = None,
    ) -> dict[str, dict[str, dict[int, float]]]:
        """
        Report columns per group/epoch using each channel's reducer.

        The most recent session is used by default, and only
        ``ReportableChannel`` classes contribute columns in the output.

        Parameters:
            session: name of the training session to process
        """

        if session is None:
            if not len(self.record_index):
                return {}
            session = self.record_index[-1].session

        selected = self.record_index.select(session=session)
        if not len(selected):
            raise KeyError(session)

        # select only those records whose channel has a defined report
        reportable = selected.where(
            lambda r: issubclass(
                selected.channel(r.channel), ReportableChannel
            )
        )

        result = {}
        group_summaries = reportable.summaries("group", "epoch")
        for (group, epoch), summaries in group_summaries.items():
            for name, summary in summaries.items():
                channel = selected.channel(name)

                # sanity check channel is reportable
                assert issubclass(channel, ReportableChannel)
                for metric, value in channel.report(summary).items():
                    value = float(value)
                    metric_valid = (
                        isinstance(metric, str) and metric and isfinite(value)
                    )
                    if not metric_valid:
                        raise ValueError(
                            "Reports require named, finite numeric columns"
                        )

                    epochs = result.setdefault(group, {}).setdefault(
                        metric, {}
                    )
                    if epoch in epochs:
                        raise ValueError(
                            f"Conflicting report column: {metric}"
                        )

                    epochs[epoch] = value

        return result
