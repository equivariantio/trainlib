"""
Artifact utilities and explicit JSON codecs for recorded observations.
"""

import os
import json
import tempfile
from typing import Any
from pathlib import Path
from contextlib import contextmanager
from collections.abc import Iterable, Iterator

from trainlib.record import RecordIndex, RecordChannel


def write_bytes(path: str | Path, content: bytes) -> None:
    """
    Byte content writing helper.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")

    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path: str | Path, value: Any) -> None:
    write_bytes(
        path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    )


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


@contextmanager
def exclusive_directory(path: Path) -> Iterator[None]:
    """Directory writer lock."""

    path.mkdir(parents=True, exist_ok=True)
    lock = path / ".experiment.lock"

    with lock.open("x") as stream:
        stream.write(str(os.getpid()))

    try:
        yield
    finally:
        lock.unlink()


def write_records(
    path: Path,
    records: RecordIndex,
) -> None:
    """
    Write event records as JSON.
    """

    rows = [
        {
            "session": record.session,
            "group": record.group,
            "epoch": record.epoch,
            "batch": record.batch,
            "channel": record.channel,
            "value": records.channel(record.channel).encode(record.value),
        }
        for record in records
    ]

    write_json(
        path,
        {
            "schema": 2,
            "channels": [channel.name for channel in records.channels],
            "records": rows,
        },
    )


def read_records(
    path: Path,
    channels: Iterable[RecordChannel[Any, Any]],
) -> RecordIndex:
    """
    Restore JSON-encoded records from disk.
    """

    payload = read_json(path)
    if payload.get("schema") != 2:
        raise ValueError("Unknown record schema")

    definitions = RecordIndex(channels=channels)
    records = RecordIndex(
        channels=(definitions.channel(name) for name in payload["channels"])
    )
    for raw in payload["records"]:
        row = dict(raw)
        channel = records.channel(row.pop("channel"))
        records.add(channel, channel.decode(row.pop("value")), **row)

    return records
