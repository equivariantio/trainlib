"""Training session management and scoped resources."""

from __future__ import annotations

import json
from math import isfinite
from typing import Any, TypedDict
from pathlib import Path
from contextlib import ExitStack, contextmanager
from collections.abc import Mapping, Generator

from torch.utils.tensorboard import SummaryWriter

from trainlib.record import RecordIndex
from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveData
from trainlib.tabulator import Tabulator
from trainlib.utils.module import ModelWrapper
from trainlib.utils.console import ConsoleDisplay
from trainlib.console.output import RunOutput


class ReporterKwargs(TypedDict, total=False):
    progress: bool
    console: bool
    tensorboard: bool
    tblog_dir: str | Path
    trace_graph: bool
    tabulator_type: type[Tabulator]
    run_label: str
    display: str
    width: int | None
    metadata: Mapping[str, Any] | None


class Reporter[D: ObjectiveData, O]:
    """Console, progress bar, and TensorBoard outputs for a Trainer.

    Reportable channels provide columns for console and TensorBoard outputs.
    ``write_records`` can be overridden for additional live output formats.
    """

    def __init__(
        self,
        *,
        progress: bool = True,
        console: bool = True,
        tensorboard: bool = True,
        tblog_dir: str | Path = "tblog/",
        trace_graph: bool = False,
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
        self.tensorboard = tensorboard
        self.tblog_dir = Path(tblog_dir)
        self.trace_graph = trace_graph
        self.tabulator_type = tabulator_type

    @contextmanager
    def session(
        self,
        name: str,
        *,
        summary_writer: SummaryWriter | None = None,
        summarize_every: int = 1,
        start_position: int = 0,
        final_report: bool = True,
    ) -> Generator[ReportingSession[D, O], None, None]:
        """Provide live resources for a training session.

        This method is the entry point for working with properly
        context-wrapped state writers and readers during training (namely
        ``Trainer.train()``).

        Any supplied writers are borrowed and flushed on exit, whereas writers
        explicitly created here are simply closed. If an explicit writer is
        provided, TensorBoard recording will be enabled even if automatic
        creation is disabled with ``tensorboard=False``.

        ``start_position`` skips records already present in the caller's index
        before the session begins (e.g., to facilitate more accurate reporting
        when continuing a previous training session).
        """
        if summarize_every < 1:
            raise ValueError("summarize_every must be positive")
        if start_position < 0:
            raise ValueError("start_position must be nonnegative")

        with ExitStack() as resources:
            writer = summary_writer
            if writer is not None:
                resources.callback(writer.flush)
            elif self.tensorboard:
                from torch.utils.tensorboard import SummaryWriter

                writer = SummaryWriter(str(self.tblog_dir / name))
                resources.callback(writer.close)

            if writer is not None and self.metadata:
                writer.add_text(
                    "run/config",
                    json.dumps(self.metadata, indent=2, sort_keys=True),
                    0,
                )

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

            yield ReportingSession(
                self, name, writer, output, summarize_every, start_position
            )

    def write_records(
        self,
        records: RecordIndex,
        *,
        session: str,
        epoch: int,
        writer: SummaryWriter | None,
        output: RunOutput | None = None,
    ) -> None:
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
                        "epoch": int(step),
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

        if writer is not None:
            for group, table in tables.items():
                for step, row in table.iterrows():
                    for name, value in row.dropna().items():
                        prefix = "final/" if session == "final" else ""
                        writer.add_scalar(
                            f"{prefix}{group}-{name}", value, int(step)
                        )


class ReportingSession[D: ObjectiveData, O]:
    """Transient output state for reporting sessions.

    This class handles key reporting objects like TensorBoard writers, progress
    bars in the console, summary outputs, etc in a session. A
    ``ReportingSession`` instance is supplied by ``Reporter.session()`` for use
    in ``with`` contexts, providing handles for state changes in reporting
    phases.
    """

    def __init__(
        self,
        reporter: Reporter[D, O],
        name: str,
        writer: SummaryWriter | None,
        output: RunOutput,
        summarize_every: int,
        start_position: int = 0,
    ) -> None:
        self.reporter = reporter
        self.name = name
        self.writer = writer
        self.output = output
        self.summarize_every = summarize_every
        self._position = start_position
        self._graph_written = False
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

    def trace(self, estimator: Estimator[D], batch: D) -> None:
        if self.writer is None:
            return

        if self.reporter.trace_graph and not self._graph_written:
            self.writer.add_graph(ModelWrapper(estimator), (batch,))
            self._graph_written = True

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
        self.reporter.write_records(
            pending,
            session=self.name,
            epoch=epoch,
            writer=self.writer,
            output=self.output,
        )

        if self.writer is not None:
            self.writer.flush()

        self._position = end
