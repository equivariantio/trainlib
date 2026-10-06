"""
Training session management and scoped resources
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING
from pathlib import Path
from contextlib import ExitStack, contextmanager
from collections.abc import Iterator

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from trainlib.record import Record, RecordIndex, ScalarRecord
from trainlib.objective import ObjectiveKwargs
from trainlib.tabulator import Tabulator
from trainlib.utils.module import ModelWrapper

if TYPE_CHECKING:
    from trainlib.trainer import Trainer

class Reporter[Kw: ObjectiveKwargs, O]:
    """
    Console, progress bar, and TensorBoard outputs for a Trainer.

    ``write_records`` should be overridden as needed to interpret non-scalar
    ``Measure`` observations.
    """

    def __init__(
        self,
        trainer: Trainer[Any, Kw, O],
        *,
        progress: bool = True,
        console: bool = True,
        tensorboard: bool = True,
        tblog_dir: str | Path = "tblog/",
        trace_graph: bool = False,
        tabulator_type: type[Tabulator[O]] = Tabulator,
    ) -> None:
        self.trainer = trainer
        self.progress = progress
        self.console = console
        self.tensorboard = tensorboard
        self.tblog_dir = Path(tblog_dir)
        self.trace_graph = trace_graph
        self.tabulator_type = tabulator_type

    @property
    def record_index(self) -> RecordIndex[Record[O] | ScalarRecord]:
        return self.trainer.record_index

    @contextmanager
    def session(
        self,
        name: str,
        *,
        summary_writer: SummaryWriter | None = None,
        summarize_every: int = 1,
    ) -> "Iterator[ReportingSession[Kw, O]]":
        """
        Provide live resources for one training session.

        Supplied writers are borrowed and flushed on exit whereas created
        writers are closed. Providing an explicit writer enables TensorBoard
        even when automatic creation is disabled with ``tensorboard=False``.
        """

        if summarize_every < 1:
            raise ValueError("summarize_every must be positive")

        with ExitStack() as resources:
            writer = summary_writer
            if writer is not None:
                resources.callback(writer.flush)
            elif self.tensorboard:
                from torch.utils.tensorboard import SummaryWriter

                writer = SummaryWriter(str(self.tblog_dir / name))
                resources.callback(writer.close)

            bar = None
            if self.progress:
                bar = resources.enter_context(tqdm(total=0, unit="batch"))

            yield ReportingSession(self, name, writer, bar, summarize_every)

    def write_records(
        self,
        records: RecordIndex[Record[O] | ScalarRecord],
        *,
        session: str,
        epoch: int,
        writer: SummaryWriter | None,
    ) -> None:
        """
        Export weighted scalars.

        This should be overridden to interpret a workflow-specific ``O``.
        """

        report = self.tabulator_type(records)
        if self.console:
            text = report.text(session, epoch=epoch)
            if text:
                tqdm.write(f"==== Epoch [{epoch}] summary ====\n{text}")

        if writer is not None:
            for group, table in report.tables(session).items():
                for step, row in table.iterrows():
                    for name, value in row.dropna().items():
                        writer.add_scalar(f"{group}-{name}", value, int(step))


class ReportingSession[Kw: ObjectiveKwargs, O]:
    """
    Transient output state for reporting sessions.
    """

    def __init__(
        self,
        reporter: Reporter[Kw, O],
        name: str,
        writer: SummaryWriter | None,
        bar: tqdm | None,
        summarize_every: int,
    ) -> None:
        self.reporter = reporter
        self.name = name
        self.writer = writer
        self.bar = bar
        self.summarize_every = summarize_every
        self._position = len(reporter.record_index)
        self._graph_written = False

    def start_phase(
        self, mode: str, group: str, epoch: int, total: int | None = None
    ) -> None:
        if self.bar is not None:
            self.bar.set_postfix_str("", refresh=False)
            self.bar.set_description(
                f"Epoch {epoch} | {mode} | {group}", refresh=False
            )
            if total is not None:
                self.bar.reset(total=total)

    def advance(self, loss: float) -> None:
        if self.bar is not None:
            self.bar.set_postfix(loss=f"{loss:.4g}", refresh=False)
            self.bar.update(1)

    def trace(self, batch: Kw) -> None:
        if self.writer is None:
            return

        if self.reporter.trace_graph and not self._graph_written:
            self.writer.add_graph(
                ModelWrapper(self.reporter.trainer.estimator), batch
            )
            self._graph_written = True

    def epoch_completed(self, epoch: int) -> None:
        if epoch % self.summarize_every == 0:
            self.summarize(epoch)

    def summarize(self, epoch: int) -> None:
        end = len(self.reporter.record_index)
        if end == self._position:
            return

        pending = self.reporter.record_index[self._position : end]
        self.reporter.write_records(
            pending,
            session=self.name,
            epoch=epoch,
            writer=self.writer,
        )

        if self.writer is not None:
            self.writer.flush()

        self._position = end
