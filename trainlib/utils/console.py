"""Bounded console tables and shared live run displays."""

from time import monotonic

from rich.console import Console
from domainlib.console.session import ConsoleSession
from domainlib.console.messages import OutputLine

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

    @property
    def live(self):
        return self._session.live if self._session is not None else None

    def __enter__(self):
        if self._session is not None:
            raise RuntimeError("Console display is already active")
        self.session_started = monotonic()
        self.session_elapsed = None
        self._animation_frame = 0
        session = ConsoleSession(self, **self._display_options)
        session.start()
        self._session = session
        return self

    def __exit__(self, *exc):
        self.finish()
        try:
            self._session.close(interrupted=exc[0] is not None)
        finally:
            self._session = None

    def _changed(self, *, force=False):
        if self._session is not None:
            self._session.publish(force=force)

    def message(self, message: str | OutputLine) -> None:
        if self._session is None:
            text = message.text if isinstance(message, OutputLine) else message
            super().message(text)
        else:
            self._session.message(message)
