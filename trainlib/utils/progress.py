"""Utilities for supplying broadly readable progress data."""

import os
import json
import tempfile
import warnings
from time import time
from uuid import uuid4
from typing import Any
from hashlib import sha256
from pathlib import Path
from threading import Event, RLock, Thread
from collections import deque, OrderedDict

from domainlib.console.messages import OutputLine, MAX_LINE_LENGTH


def _write_json(path: Path, value: Any) -> None:
    """Replace a progress snapshot."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, allow_nan=False, separators=(",", ":"))
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".snapshot-")

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class ProgressWriter:
    """Manage training sessions events in one parent process.

    This class helps manage event outputs, and is independent of the console
    renderer and any viewer connection. Writes run on one background thread at
    most four times per second.

    Output lines that are "completed" are tracked as history, whereas
    "incomplete" stream lines only replace the current tail (allowing for
    appropriate representation of, e.g., updating progress bars.

    The pending queue has a fixed size so unusually noisy output doesn't
    ultimately stall training or grow unbounded in memory.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.session = uuid4().hex
        self.started = time()
        self.ended: float | None = None
        self.interrupted = False
        self.state: dict[str, Any] = {}
        self.pending: deque[dict[str, Any]] = deque(maxlen=4096)
        self.lines: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.recent: deque[dict[str, Any]] = deque(maxlen=100)
        self.metrics: dict[
            str, dict[tuple[str, str, int], dict[str, Any]]
        ] = {}
        self.metric_paths: dict[str, str] = {}
        self.dropped = 0
        self.sequence = 0
        self.chunk = 0
        self.chunk_size = 0
        self.previous: dict[str, tuple] = {}
        self.lock = RLock()
        self.stop = Event()
        self.thread = Thread(target=self._run, daemon=True)

    def start(self) -> None:
        """Start progress session."""
        self.thread.start()

    def publish(self, state: dict[str, Any]) -> None:
        """Replace pending state."""
        with self.lock:
            for name, row in state.get("runs", {}).items():
                transition = (row["status"], row["epoch"], row["phase"])
                if self.previous.get(name) != transition:
                    self.event(
                        "progress",
                        run=name,
                        **{
                            key: row[key]
                            for key in ("status", "epoch", "phase")
                        },
                    )
                    self.previous[name] = transition

            self.state = {**state, "updated_at": time()}

    def event(self, kind: str, **values: Any) -> None:
        """Queue a non-IO-blocking event."""
        with self.lock:
            if len(self.pending) == self.pending.maxlen:
                self.dropped += 1

            self.pending.append({"kind": kind, "time": time(), **values})

    def message(self, message: str | OutputLine) -> None:
        """Capture completed lines and replace progress-bar updates."""
        if isinstance(message, str):
            for line in message.splitlines() or [""]:
                self.message(OutputLine(line, ""))

            return

        row = {
            "text": message.text[-MAX_LINE_LENGTH:],
            "source": message.source,
            "time": time(),
        }
        with self.lock:
            if message.complete:
                self.lines.pop(message.source, None)
                self.event("output", **row)
            else:
                self.lines[message.source] = row
                self.lines.move_to_end(message.source)
                while len(self.lines) > 100:
                    self.lines.popitem(last=False)

    def close(self, *, interrupted: bool) -> None:
        """Close session and flush through a final snapshot before exit."""
        with self.lock:
            self.ended = time()
            self.interrupted = interrupted

        self.stop.set()
        self.thread.join()

    def _run(self) -> None:
        try:
            while not self.stop.wait(0.25):
                self._flush()

            self._flush()
        except (OSError, TypeError, ValueError) as error:
            warnings.warn(f"Web progress unavailable: {error}", stacklevel=2)

    def _flush(self) -> None:
        with self.lock:
            state = dict(self.state)
            events = list(self.pending)
            self.pending.clear()
            if self.dropped:
                omission = {
                    "kind": "output",
                    "time": time(),
                    "source": "",
                    "text": f"{self.dropped} pending events omitted",
                }
                events.insert(0, omission)
                self.dropped = 0

            lines = list(self.lines.values())
            ended, interrupted = self.ended, self.interrupted

        dirty = set()
        for event in events:
            self.sequence += 1
            event["sequence"] = self.sequence
            if self.chunk_size == 256:
                self.chunk += 1
                self.chunk_size = 0

            path = (
                self.directory / self.session / f"events-{self.chunk:05}.jsonl"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")

            self.chunk_size += 1

            if event["kind"] == "output":
                self.recent.append(event)
            elif event["kind"] == "metrics":
                name = event["run"]
                metrics = self.metrics.setdefault(name, {})
                for row in event["rows"]:
                    key = (event["session"], row["group"], row["epoch"])
                    metrics[key] = {"session": event["session"], **row}

                dirty.add(name)

        for name in dirty:
            key = sha256(name.encode()).hexdigest()[:16]
            relative = f"{self.session}/metrics/{key}.json"
            _write_json(
                self.directory / relative, list(self.metrics[name].values())
            )
            self.metric_paths[name] = relative

        snapshot = {
            "schema": 1,
            **state,
            "session": self.session,
            "started_at": self.started,
            "ended_at": ended,
            "interrupted": interrupted,
            "heartbeat_at": time(),
            "sequence": self.sequence,
            "history": {
                "directory": self.session,
                "chunks": self.chunk + 1 if self.chunk_size else 0,
            },
            "metrics": self.metric_paths,
            "recent": list(self.recent),
            "streams": lines,
        }
        _write_json(self.directory / "state.json", snapshot)
