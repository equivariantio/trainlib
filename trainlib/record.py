"""Channel-based record keeping for training events.

Recorded observations are ideally stable object snapshots, e.g., with tensors
detached or other mutable state copied as needed before recording.
"""

from __future__ import annotations

from typing import Any, overload
from inspect import isabstract
from dataclasses import dataclass
from collections.abc import Callable, Iterable, Iterator, Sequence

from trainlib.channel import Channel, ReducableChannel, ReportableChannel


@dataclass(frozen=True, eq=False)
class Record[V]:
    """Channel-specific record of event metadata.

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
    """Record collection with access operations.

    Rather than simply collecting records in a plain set, a ``RecordIndex`` is
    meant to make them available in a flexible way without some preset indexed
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
        """Record index length as the number of the contained records."""
        return len(self._records)

    def __iter__(self) -> Iterator[Record[Any]]:
        """Provide an iterator over indexed records."""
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
        """Validate and register provided channel types."""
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
        """Get a registered record channel by name."""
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
        """Create and add a new record for the specified channel."""
        self.register(channel)
        self._records.append(
            Record(session, group, epoch, batch, channel.name, value)
        )

    def select(self, **fields: Any) -> RecordIndex:
        """Select records with matching metadata.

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
        """Get values from a provided channel, optionally filtered by metadata.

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
        self, channel: type[ReducableChannel[V, Any, R]], **fields: Any
    ) -> R:
        """Apply reduction operation to records in a filtered channel."""
        if not isinstance(channel, type) or not issubclass(channel, Channel):
            raise TypeError("Reduce a registered ReducableChannel class")

        if not issubclass(channel, ReducableChannel):
            raise ValueError(f"Raw channel has no reducer: {channel.name}")

        values = self.values(channel, **fields)
        if not values:
            raise ValueError(f"Cannot reduce an empty channel: {channel.name}")

        return channel.reduce(values)

    def summaries(self, *fields: str) -> dict[tuple[Any, ...], dict[str, Any]]:
        """Reduce groups of records.

        This method performs a group-by on the provided fields, then factors
        out the channel from each. The channel-wise reduction operation is then
        performed on those channel factored groups to yield a collection of
        summaries (indexed first by the group-by attributes, then by the
        channel name).

        For example, ``RecordProcess.metric_groups`` calls
        ``.summaries("group", "epoch")``; breaking this down:

        - The group by will collect up to 3 records for each group-epoch index:

            ("train", 0): [<duration>, <loss>, <measure>]
            ("train", 1): [<duration>, <loss>, <measure>]
            ...
        - DurationChannel and LossChannel are Reportable, which means they're
          Reducable. The measure channel may or may not be.
        - So each ``group`` has at least 2 records, which we'll just take as
          DurationChannel and LossChannel. This record collection is further
          grouped by channel, and these two are clearly different types, so
          ``events`` in the inner loop is just a RecordIndex with a single
          record for each iteration. ``events.reduce`` therefore should
          *effectively* do nothing except possibly translate the value type
          ``V`` to ``R``.

        In total, ``result`` will be something like

        .. code-block:: python

            {
                ("train", 0): {"epoch_duration": a, "loss", b}
                ("train", 1): {"epoch_duration": c, "loss", d}
                ...
            }

        which is ultimately a very trivial transformation since we have such
        unique indexes out-of-the-box in this example. Note that a/b/c/d here
        are still the reduced values, the ``R``-typed outputs from the
        respective ``Channel.reduce()`` calls. As fully expanded values, you
        could therefore have the following, if you loss/optimization strategy
        emitted two loss terms:

        .. code-block:: python

            {
                ("train", 0): {
                    "epoch_duration": 1.1,
                    "loss", {
                        "loss_1": 2.5,
                        "loss_2": 7.2
                    }
                },
                ("train", 1): {
                    "epoch_duration": 1.2,
                    "loss", {
                        "loss_1": 2.4,
                        "loss_2": 7.1
                    }
                },
                ...
            }
        """
        result = {}
        for key, group in self.group_by(*fields).items():
            reduced = {}
            for (name,), events in group.group_by("channel").items():
                channel = self.channel(name)
                if issubclass(channel, ReducableChannel):
                    reduced[name] = events.reduce(channel)
            if reduced:
                result[key] = reduced

        return result


type MetricHistory = dict[str, dict[str, dict[str, dict[int, float]]]]


class ReportIndex(RecordIndex):
    """Dedicated report index for final observations and metric history.

    The full raw observations are still retained in the complete record
    archive, but this construct is intended for leaner operations used in
    preparing standard tables and figures without requiring reads to an entire
    archive (which anecdotally can very large/slow).
    """

    def __init__(
        self,
        final: RecordIndex,
        metric_history: MetricHistory,
        *,
        last_session: str | None,
        epochs: int,
    ) -> None:
        super().__init__(final, channels=final.channels)
        self.metric_history = metric_history
        self.last_session = last_session
        self.epochs = epochs


class RecordProcessor:
    """Generic record processing for tables and figures.

    This class is built around a provided ``RecordIndex``

    Custom processors inspecting raw non-final observations should set
    ``requires_full_records = True`` for regenerating experiment reports.
    """

    requires_full_records = False

    def __init__(self, record_index: RecordIndex) -> None:
        self.record_index = record_index

    @property
    def sessions(self) -> tuple[str, ...]:
        """Get recorded sessions, including cached metric-only histories."""
        if isinstance(self.record_index, ReportIndex):
            return tuple(self.record_index.metric_history)

        return tuple(
            dict.fromkeys(record.session for record in self.record_index)
        )

    @property
    def records(self) -> tuple[Record[Any], ...]:
        return tuple(self.record_index)

    def scores(
        self,
        session: str | None = None,
        *,
        groups: Sequence[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Reduce a single recorded snapshot to group/metric scores.

        Note: this method should only be called after filtering down records by
        channel or epoch. Involved records should only be those taken from a
        *single epoch*. So you might have records from the same epoch across
        groups like the following, in our (group, epoch) groupby-style
        representation:

        .. code-block:: python

            ("train", 0): {
                "epoch_duration": ta,
                "loss", {
                    "loss_1": tb1,
                    "loss_2": tb2
                }
            }

            ("val", 0): {
                "epoch_duration": va,
                "loss", {
                    "loss_1": vb1,
                    "loss_2": vb2
                }
            },

        The ``metric_groups`` call turns these to

        .. code-block:: python

            {
                "train": {
                    "epoch_duration.seconds": {
                        0: ta,
                    },
                    "loss.loss_1": {
                        0: tb1,
                    },
                    "loss.loss_2": {
                        0: tb2,
                    },
                },
                "val": {
                    "epoch_duration.seconds": {
                        0: va,
                    },
                    "loss.loss_1": {
                        0: vb1,
                    },
                    "loss.loss_2": {
                        0: vb2,
                    },
                },
            }

        If we had specified ``groups=["train"]``, then the final output filters
        down to that key and strips the epoch indexing, giving us:

        .. code-block:: python

            {
                "train": {
                    "epoch_duration.seconds": ta,
                    "loss.loss_1": tb1,
                    "loss.loss_2": tb2,
                },
            }
        """
        metrics = self.metric_groups(session)

        # use groups to filter keys, otherwise take all keys from `metrics`
        selected = tuple(metrics) if groups is None else tuple(groups)
        if not selected or set(selected) - metrics.keys():
            raise ValueError("Select known, non-empty score groups")

        epochs = set()
        for group in selected:
            for values in metrics[group].values():
                epochs.update(values)

        # check our records only include observations from a single epoch
        if len(epochs) != 1:
            raise ValueError("Scores must describe one model snapshot")

        scores = {}
        for group in selected:
            scores[group] = {
                name: next(iter(values.values()))
                for name, values in metrics[group].items()
            }

        return scores

    def metric_groups(
        self,
        session: str | None = None,
    ) -> dict[str, dict[str, dict[int, float]]]:
        """Report channel-qualified columns per group/epoch using each reducer.

        The most recent session is used by default, and only
        ``ReportableChannel`` classes contribute columns in the output.

        Carrying with the example provided in ``RecordIndex.summaries()``, the
        output of this method effectively just reindexes the recording
        groupings (but doesn't ultimately leverage any epoch-wise reductions
        b/c there's just one recorded value per epoch). The ``result`` here
        will look like:

        .. code-block:: python

            {
                "train": {
                    "epoch_duration.seconds": {
                        0: a,
                        1: c,
                    },
                    "loss.loss_1": {
                        0: b1,
                        1: d1,
                        ...
                    },
                    "loss.loss_2": {
                        0: b2,
                        1: d2,
                        ...
                    },
                    ...
                },
                ...
            }

        Parameters:
            session: name of the training session to process
        """
        if isinstance(self.record_index, ReportIndex):
            if session is None:
                session = self.record_index.last_session
            if session is None:
                return {}

            return self.record_index.metric_history[session]

        # if session not provided, attempt to infer based on most recent record
        if session is None:
            if not len(self.record_index):
                return {}
            session = self.record_index[-1].session

        # select all session records
        session_records = self.record_index.select(session=session)
        if not len(session_records):
            raise KeyError(session)

        # select only those records whose channel has a defined report;
        # ReportableChannels give labeled numerical reductions via .report()
        reportable = session_records.where(
            lambda r: issubclass(
                session_records.channel(r.channel), ReportableChannel
            )
        )

        # recall that summaries here will be dicts providing labeled reductions
        group_summaries = reportable.summaries("group", "epoch")

        result = {}
        for (group, epoch), summaries in group_summaries.items():
            # summaries could be, e.g., {"epoch_duration": a, "loss", b}
            for name, summary in summaries.items():
                channel = session_records.channel(name)

                # sanity check channel is reportable
                assert issubclass(channel, ReportableChannel)

                # e.g., channel.report(b) -> {"mse": b}
                for metric, value in channel.report(summary).items():
                    epochs = result.setdefault(group, {}).setdefault(
                        f"{name}.{metric}", {}
                    )
                    if epoch in epochs:
                        raise ValueError(
                            f"Conflicting report column: {name}.{metric}"
                        )

                    epochs[epoch] = value

        return result
