"""Run-scoped progress shared by local and worker execution."""

from typing import Any, Protocol
from dataclasses import field, dataclass
from collections.abc import Mapping, Sequence

from domainlib.console.messages import OutputLine


@dataclass
class RunProgress:
    """Run progress state."""

    epoch: int = 0
    max_epochs: int = 0
    horizon: int = 0
    stagnant: set[int] = field(default_factory=set)
    phase: str = ""
    count: int = 0
    total: int | None = None


class RunOutput(Protocol):
    """Progress reporting operations for Runs and their Reporters."""

    def start_phase(
        self, label: str, total: int | None, *, name: str = ""
    ) -> None: ...

    def advance(
        self, loss: float | None = None, *, name: str = ""
    ) -> None: ...

    def training_progress(
        self,
        name: str,
        epoch: int,
        total: int,
        patience: int | None = None,
        stagnant: int = 0,
    ) -> None: ...

    def summary(self, tables: Mapping[str, Any], title: str) -> None: ...

    def metrics(
        self, name: str, session: str, rows: Sequence[Mapping[str, Any]]
    ) -> None: ...

    def message(self, message: str | OutputLine) -> None: ...

    def run_seconds(self, name: str) -> float | None: ...
