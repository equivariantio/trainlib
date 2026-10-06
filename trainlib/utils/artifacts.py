"""Atomic artifacts and explicit JSON codecs for recorded observations."""

import os
import json
import tempfile
from typing import Any
from pathlib import Path
from contextlib import contextmanager
from collections.abc import Callable, Iterator

from trainlib.record import Record, RecordIndex, ScalarRecord


def write_bytes(path: str | Path, content: bytes) -> None:
    """Replace an artifact only after its complete contents are written."""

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


def write_records[O](
    path: Path,
    records: RecordIndex[Record[O] | ScalarRecord],
    encode: Callable[[O], Any],
) -> None:
    rows = []
    for record in records:
        row = {
            "session": record.session,
            "group": record.group,
            "epoch": record.epoch,
            "batch": record.batch,
        }

        if isinstance(record, ScalarRecord):
            row.update(
                kind="scalar",
                observation=record.observation,
                name=record.name,
                weight=record.weight,
            )
        else:
            row.update(
                kind="observation", observation=encode(record.observation)
            )

        rows.append(row)

    write_json(path, {"schema": 1, "records": rows})


def read_records[O](
    path: Path,
    decode: Callable[[Any], O],
) -> RecordIndex[Record[O] | ScalarRecord]:
    payload = read_json(path)
    if payload.get("schema") != 1:
        raise ValueError("Unknown record schema")

    records = RecordIndex()
    for raw in payload["records"]:
        row = dict(raw)
        kind = row.pop("kind")

        if kind == "scalar":
            records.add(ScalarRecord(**row))
        elif kind == "observation":
            row["observation"] = decode(row["observation"])
            records.add(Record(**row))
        else:
            raise ValueError(f"Unknown record kind: {kind}")

    return records
