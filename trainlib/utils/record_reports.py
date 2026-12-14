"""Utilities for reporting artifacts.

These principally focus on handling readers/writers for light weight report
operations, outside of larger reads/writes for the full record store.
"""

from json import JSONDecodeError
from typing import Any, cast, Literal, TypedDict
from pathlib import Path
from collections.abc import Iterable

from trainlib.record import (
    RecordIndex,
    ReportIndex,
    MetricHistory,
    RecordProcessor,
)
from trainlib.channel import Channel
from trainlib.utils.artifacts import (
    read_json,
    write_json,
    read_records,
    write_records,
)

type _JSONMetricHistory = dict[str, dict[str, dict[str, dict[str, float]]]]


class _SavedHistory(TypedDict):
    schema: Literal[1]
    archive: dict[str, int]
    final: dict[str, int]
    metrics: _JSONMetricHistory
    last_session: str | None
    epochs: int


def _signature(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def write_record_reports(path: Path, records: RecordIndex) -> ReportIndex:
    """Prepare metric histories and retain all final observations."""
    history = {}
    for (session,), events in records.group_by("session").items():
        history[session] = RecordProcessor(events).metric_groups(session)

    final = records.select(session="final")
    last_session = records[-1].session if len(records) else None
    epochs = max(
        (record.epoch for record in records if record.session != "final"),
        default=0,
    )
    final_path = path.with_name("final-records.json")
    write_records(final_path, final)

    # publish the history last
    payload = {
        "schema": 1,
        "archive": _signature(path),
        "final": _signature(final_path),
        "metrics": history,
        "last_session": last_session,
        "epochs": epochs,
    }
    write_json(path.with_name("metric-history.json"), payload)

    return ReportIndex(
        final, history, last_session=last_session, epochs=epochs
    )


def _saved_history(path: Path) -> _SavedHistory | None:
    try:
        history = read_json(path.with_name("metric-history.json"))
        current = (
            history.get("schema") == 1
            and history.get("archive") == _signature(path)
            and history.get("final")
            == _signature(path.with_name("final-records.json"))
        )
    except (FileNotFoundError, JSONDecodeError):
        return None

    return cast(_SavedHistory, history) if current else None


def _restore_epochs(history: _JSONMetricHistory) -> MetricHistory:
    return {
        session: {
            group: {
                metric: {int(epoch): value for epoch, value in values.items()}
                for metric, values in metrics.items()
            }
            for group, metrics in groups.items()
        }
        for session, groups in history.items()
    }


def read_record_reports(
    path: Path,
    channels: Iterable[type[Channel[Any, Any]]],
    *,
    refresh: bool = False,
    include_final: bool = True,
) -> ReportIndex:
    """Read reporting artifacts, deriving missing/stale files in one pass.

    The full archive is read only when artifacts need building. ``refresh``
    recomputes histories with the current channel reducers/reporters.
    """
    path = Path(path)
    channels = tuple(channels)
    history = None if refresh else _saved_history(path)
    if history is None:
        report = write_record_reports(path, read_records(path, channels))
        if include_final:
            return report

        return ReportIndex(
            RecordIndex(channels=channels),
            report.metric_history,
            last_session=report.last_session,
            epochs=report.epochs,
        )

    final = (
        read_records(path.with_name("final-records.json"), channels)
        if include_final
        else RecordIndex(channels=channels)
    )

    return ReportIndex(
        final,
        _restore_epochs(history["metrics"]),
        last_session=history["last_session"],
        epochs=history["epochs"],
    )
