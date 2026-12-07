"""Training session management and reporting resources."""

from __future__ import annotations

from math import isfinite
from typing import Any, cast, TypedDict
from contextlib import ExitStack, contextmanager
from collections.abc import Mapping, Generator

from pandas import DataFrame

from trainlib.record import RecordIndex
from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveData
from trainlib.tabulator import Tabulator
from trainlib.utils.console import ConsoleDisplay
from trainlib.console.output import RunOutput


class ReporterKwargs(TypedDict, total=False):
    """Reporter arguments."""

    progress: bool
    console: bool
    tabulator_type: type[Tabulator]
    run_label: str
    display: str
    width: int | None
    output: RunOutput | None
    metadata: Mapping[str, Any] | None


class Reporter[D: ObjectiveData, O]:
    """Console and live progress output manager.

    Reportable channels provide the metric columns sent to the run output.
    ``write_records`` can be overridden for additional live output formats.
    """

    def __init__(
        self,
        *,
        progress: bool = True,
        console: bool = True,
        tabulator_type: type[Tabulator] = Tabulator,
        run_label: str = "",
        display: str = "auto",
        width: int | None = None,
        output: RunOutput | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.run_label = run_label
        self.display = display
        self.width = width
        self.output = output
        self.metadata = dict(metadata or {})
        self.progress = progress
        self.console = console
        self.tabulator_type = tabulator_type

    @contextmanager
    def session(
        self,
        name: str,
        *,
        summarize_every: int = 1,
        start_position: int = 0,
        final_report: bool = True,
    ) -> Generator[ReportingSession[D, O], None, None]:
        """Provide live resources for a training session.

        This method is the entry point for working with properly
        context-wrapped state writers and readers during training (namely
        ``Trainer.train()``).

        ``start_position`` skips records already present in the caller's index
        before the session begins (e.g., to facilitate more accurate reporting
        when continuing a previous training session).
        """
        if summarize_every < 1:
            raise ValueError("summarize_every must be positive")
        if start_position < 0:
            raise ValueError("start_position must be nonnegative")

        with ExitStack() as resources:
            output = self.output
            if output is None:
                output = resources.enter_context(
                    ConsoleDisplay(
                        mode=self.display,
                        width=self.width,
                        enabled=self.progress or self.console,
                        final_report=final_report,
                    )
                )

            yield self._create_session(
                resources, name, output, summarize_every, start_position
            )

    def _create_session(
        self,
        resources: ExitStack,
        name: str,
        output: RunOutput,
        summarize_every: int,
        start_position: int,
    ) -> ReportingSession[D, O]:
        """Assemble session state and register any resources for cleanup."""
        return ReportingSession(
            self, name, output, summarize_every, start_position
        )

    def write_records(
        self,
        records: RecordIndex,
        *,
        session: str,
        epoch: int,
        output: RunOutput | None = None,
    ) -> Mapping[str, DataFrame]:
        """Export numeric columns from all reportable channels."""
        report = self.tabulator_type(records)
        tables = report.tables(session)
        if output is not None:
            rows: list[dict[str, Any]] = []
            for group, table in tables.items():
                for step, row in table.iterrows():
                    values = {
                        str(key): float(value)
                        for key, value in row.dropna().items()
                        if isfinite(float(value))
                    }
                    row_data = {
                        "group": group,
                        "epoch": int(cast(int, step)),
                        "values": values,
                    }
                    rows.append(row_data)

            if rows:
                output.metrics(self.run_label, session, rows)

        if self.console:
            title = "Final evaluation" if session == "final" else "Epoch"
            target = output or ConsoleDisplay(mode="plain", width=self.width)
            target.summary(
                report.tables(session, epoch=epoch),
                f"{self.run_label} | {title} {epoch}",
            )

        return tables


class ReportingSession[D: ObjectiveData, O]:
    """Transient output state for reporting sessions.

    This class handles progress bars and summary outputs in a session. A
    ``ReportingSession`` instance is supplied by ``Reporter.session()`` for use
    in ``with`` contexts, providing handles for state changes in reporting
    phases.
    """

    def __init__(
        self,
        reporter: Reporter[D, O],
        name: str,
        output: RunOutput,
        summarize_every: int,
        start_position: int = 0,
    ) -> None:
        self.reporter = reporter
        self.name = name
        self.output = output
        self.summarize_every = summarize_every
        self._position = start_position
        self.max_epochs = 0

    def start_phase(
        self, mode: str, group: str, epoch: int, total: int | None = None
    ) -> None:
        if self.reporter.progress:
            self.output.start_phase(
                f"{mode} | {group}",
                total,
                name=self.reporter.run_label,
            )

    def advance(self, loss: float) -> None:
        if self.reporter.progress:
            self.output.advance(loss, name=self.reporter.run_label)

    def observe_batch(self, batch: D, estimator: Estimator[D, Any]) -> None:
        """Optionally inspect a representative batch during evaluation."""

    def training_started(
        self,
        epoch: int,
        max_epochs: int,
        patience: int | None = None,
        stagnant: int = 0,
    ) -> None:
        """Set the epoch budget for the run-level progress display."""
        self.max_epochs = max_epochs
        self.patience = patience
        if self.reporter.progress:
            self.output.training_progress(
                self.reporter.run_label, epoch, max_epochs, patience, stagnant
            )

    def epoch_completed(
        self, epoch: int, records: RecordIndex, stagnant: int = 0
    ) -> None:
        if self.reporter.progress:
            self.output.training_progress(
                self.reporter.run_label,
                epoch,
                self.max_epochs,
                getattr(self, "patience", None),
                stagnant,
            )

        if epoch % self.summarize_every == 0:
            self.summarize(epoch, records)

    def summarize(self, epoch: int, records: RecordIndex) -> None:
        end = len(records)
        if end < self._position:
            raise ValueError("Reporting requires an append-only record index")
        if end == self._position:
            return

        pending = records[self._position : end]
        tables = self.reporter.write_records(
            pending,
            session=self.name,
            epoch=epoch,
            output=self.output,
        )

        self._write_tables(tables)
        self._position = end

    def _write_tables(self, tables: Mapping[str, DataFrame]) -> None:
        """Optionally send the same report tables to another output."""
