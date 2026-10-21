"""
Training session management and scoped resources
"""

from __future__ import annotations

import json
from typing import Any, TypedDict
from pathlib import Path
from contextlib import ExitStack, contextmanager
from collections.abc import Mapping, Generator

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from trainlib.record import RecordIndex
from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveData
from trainlib.tabulator import Tabulator
from trainlib.utils.module import ModelWrapper


class ReporterKwargs(TypedDict, total=False):
    progress: bool
    console: bool
    tensorboard: bool
    tblog_dir: str | Path
    trace_graph: bool
    tabulator_type: type[Tabulator]
    run_label: str
    progress_position: int
    metadata: Mapping[str, Any] | None


class Reporter[D: ObjectiveData, O]:
    """
    Console, progress bar, and TensorBoard outputs for a Trainer.

    Reportable channels provide console/TensorBoard columns automatically.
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
        progress_position: int = 0,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.run_label = run_label
        self.progress_position = progress_position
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
    ) -> Generator[ReportingSession[D, O], None, None]:
        """
        Provide live resources for one training session.

        Supplied writers are borrowed and flushed on exit whereas created
        writers are closed. Providing an explicit writer enables TensorBoard
        even when automatic creation is disabled with ``tensorboard=False``.
        ``start_position`` skips records already present in the caller's index
        before this session begins; the index itself is supplied at reporting
        calls and remains owned by the caller.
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

            bar = None
            if self.progress:
                bar = resources.enter_context(
                    tqdm(
                        total=None,
                        unit="batch",
                        position=self.progress_position,
                        leave=False,
                    )
                )

            yield ReportingSession(
                self, name, writer, bar, summarize_every, start_position
            )

    def write_records(
        self,
        records: RecordIndex,
        *,
        session: str,
        epoch: int,
        writer: SummaryWriter | None,
    ) -> None:
        """
        Export numeric columns from all reportable channels.
        """

        report = self.tabulator_type(records)
        if self.console:
            text = report.text(session, epoch=epoch)
            if text:
                title = "Final evaluation" if session == "final" else "Epoch"
                tqdm.write(f"==== {title} [{epoch}] summary ====\n{text}")

        if writer is not None:
            for group, table in report.tables(session).items():
                for step, row in table.iterrows():
                    for name, value in row.dropna().items():
                        prefix = "final/" if session == "final" else ""
                        writer.add_scalar(
                            f"{prefix}{group}-{name}", value, int(step)
                        )


class ReportingSession[D: ObjectiveData, O]:
    """
    Transient output state for reporting sessions.

    Handles key reporting objects like TensorBoard writers, progress bars in
    the console, summary outputs, etc.

    Record indices are supplied explicitly for summaries. The session retains
    only its position in the caller's append-only index.
    """

    def __init__(
        self,
        reporter: Reporter[D, O],
        name: str,
        writer: SummaryWriter | None,
        bar: tqdm | None,
        summarize_every: int,
        start_position: int = 0,
    ) -> None:
        self.reporter = reporter
        self.name = name
        self.writer = writer
        self.bar = bar
        self.summarize_every = summarize_every
        self._position = start_position
        self._graph_written = False

    def start_phase(
        self, mode: str, group: str, epoch: int, total: int | None = None
    ) -> None:
        if self.bar is not None:
            desc_str = (
                f"{self.reporter.run_label} | Epoch {epoch} | {mode} | {group}"
            )
            self.bar.set_postfix_str("", refresh=False)
            self.bar.set_description(
                desc_str.lstrip(" |"),
                refresh=False,
            )
            self.bar.reset(total=total)

    def advance(self, loss: float) -> None:
        if self.bar is not None:
            self.bar.set_postfix(loss=f"{loss:.4g}", refresh=False)
            self.bar.update(1)

    def trace(self, estimator: Estimator[D], batch: D) -> None:
        if self.writer is None:
            return

        if self.reporter.trace_graph and not self._graph_written:
            self.writer.add_graph(ModelWrapper(estimator), (batch,))
            self._graph_written = True

    def epoch_completed(self, epoch: int, records: RecordIndex) -> None:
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
        )

        if self.writer is not None:
            self.writer.flush()

        self._position = end
