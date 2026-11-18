"""Bounded console tables and shared live run displays."""

from time import monotonic
from typing import Any
from pathlib import Path
from collections.abc import Mapping, Sequence

from rich.console import Console
from domainlib.console.session import ConsoleSession
from domainlib.console.streams import forward_output
from domainlib.console.messages import OutputLine

from trainlib.utils.progress import ProgressWriter
from trainlib.console.training import TrainingView


class ConsoleDisplay(TrainingView):
    """Publish training progress while retaining producer-owned timing state."""

    def __init__(
        self,
        *,
        mode: str = "auto",
        width: int | None = None,
        enabled: bool = True,
        preview: int = 7,
        console: Console | None = None,
        final_report: bool = True,
        refresh_per_second: float = 10,
        isolated: bool | None = None,
        progress_path: Path | None = None,
    ) -> None:
        super().__init__(
            mode=mode,
            width=width,
            enabled=enabled,
            preview=preview,
            console=console,
            final_report=final_report,
            refresh_per_second=refresh_per_second,
        )
        use_process = console is None if isolated is None else isolated
        self._display_options = {
            "mode": mode,
            "enabled": enabled,
            "isolated": use_process,
            "width": width,
            "refresh_per_second": refresh_per_second,
        }
        self._session = None
        self._progress_path = progress_path
        self._progress_writer: ProgressWriter | None = None
        self._run_specs: dict[str, Mapping[str, Any]] = {}
        self._web_capture = None
        self._next_progress = 0.0

    @property
    def live(self):
        return self._session.live if self._session is not None else None

    def __enter__(self):
        if self._session is not None:
            raise RuntimeError("Console display is already active")

        self.session_started = monotonic()
        self.session_elapsed = None
        self._animation_frame = 0
        if self._progress_path is not None:
            self._progress_writer = ProgressWriter(self._progress_path)

        sink = self._progress_writer.message if self._progress_writer else None
        session = ConsoleSession(
            self, **self._display_options, message_sink=sink
        )
        session.start()
        self._session = session
        if self._progress_writer is not None:
            self._progress_writer.start()
            self._publish_progress()
            if not session.interactive:
                self._web_capture = forward_output(
                    self._progress_writer.message, tee=True
                )
                self._web_capture.__enter__()

        return self

    def __exit__(self, *exc):
        self.finish()
        try:
            if self._web_capture is not None:
                self._web_capture.__exit__(*exc)
                self._web_capture = None

            self._session.close(interrupted=exc[0] is not None)
        finally:
            self._session = None
            if self._progress_writer is not None:
                self._publish_progress()
                self._progress_writer.close(interrupted=exc[0] is not None)

    def _changed(self, *, force=False):
        if self._session is not None:
            self._session.publish(force=force)
            if force or monotonic() >= self._next_progress:
                self._next_progress = monotonic() + 0.25
                self._publish_progress()

    def set_runs(self, specs: Sequence[Mapping[str, Any]]) -> None:
        self._run_specs = {spec["name"]: spec for spec in specs}
        super().set_runs(specs)

    def _publish_progress(self) -> None:
        if self._progress_writer is None:
            return

        rows = {}
        for name, (_, status, _) in self.runs.items():
            spec = self._run_specs[name]
            epoch, total = self.epochs.get(name, (0, 0))
            phase, count, batches = self.details.get(name, ("", 0, None))
            rows[name] = {
                "group": spec.get("run_group", "runs"),
                "variant": spec.get("variant", name),
                "seed": spec.get("seed"),
                "status": status,
                "epoch": epoch,
                "max_epochs": total,
                "horizon": self.horizons.get(name, total),
                "stagnant": sorted(self.stagnant.get(name, ())),
                "window": self.windows.get(name),
                "phase": phase,
                "count": count,
                "total": batches,
                "seconds": self.run_seconds(name),
                "scores": self.results.get(name, {}),
            }

        self._progress_writer.publish({"runs": rows})

    def metrics(
        self, name: str, session: str, rows: Sequence[Mapping[str, Any]]
    ) -> None:
        """Report epoch measurements."""
        if self._progress_writer is not None:
            self._progress_writer.event(
                "metrics", run=name, session=session, rows=list(rows)
            )

    def message(self, message: str | OutputLine) -> None:
        if self._session is None:
            if self._progress_writer is not None:
                self._progress_writer.message(message)

            text = message.text if isinstance(message, OutputLine) else message
            super().message(text)
        else:
            self._session.message(message)
