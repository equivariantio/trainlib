"""
Artifact utilities and explicit JSON codecs for recorded observations
"""

import os
import json
import tempfile
from typing import Any
from pathlib import Path
from contextlib import contextmanager
from collections.abc import Iterable, Generator

from trainlib.record import RecordIndex
from trainlib.channel import Channel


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
def exclusive_directory(path: Path) -> Generator[None]:
    """
    Directory-level write lock.
    """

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
    record_path: Path,
    channels: Iterable[type[Channel[Any, Any]]],
) -> RecordIndex:
    """
    Restore JSON-encoded records from disk using the provided channels.
    """

    payload = read_json(record_path)
    if payload.get("schema") != 2:
        raise ValueError("Unknown record schema")

    # construct a lightweight RecordIndex to use as label lookup
    definitions = RecordIndex(channels=channels)

    # construct a RecordIndex to use with channels found in the payload records
    payload_channels = (definitions.channel(c) for c in payload["channels"])
    records = RecordIndex(channels=payload_channels)

    # populate final RecordIndex with channel-decoded payload records
    for raw_record in payload["records"]:
        record = dict(raw_record)

        # get the proper channel for the record's label
        channel = records.channel(record.pop("channel"))
        value = channel.decode(record.pop("value"))
        records.add(channel, value, **record)

    return records
