"""Training reports with optional PyTorch TensorBoard output."""

from __future__ import annotations

import json
from typing import Any, cast, Unpack, TYPE_CHECKING
from pathlib import Path
from contextlib import ExitStack
from collections.abc import Mapping

from pandas import DataFrame

from trainlib.backends import require_backend
from trainlib.reporter import Reporter, ReporterKwargs, ReportingSession
from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveData
from trainlib.console.output import RunOutput
from trainlib.backends.torch.module import ModelWrapper
from trainlib.backends.torch.estimator import TorchEstimator

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter


class TorchReporter[D: ObjectiveData, O](Reporter[D, O]):
    """Specialized torch Reporter.

    Designed to help with handling TensorBoard scalars, run metadata, and
    optional model graphs.
    """

    def __init__(
        self,
        *,
        tensorboard: bool = True,
        tblog_dir: str | Path = "tblog/",
        trace_graph: bool = False,
        summary_writer: SummaryWriter | None = None,
        **kwargs: Unpack[ReporterKwargs],
    ) -> None:
        super().__init__(**kwargs)
        self.tensorboard = tensorboard
        self.tblog_dir = Path(tblog_dir)
        self.trace_graph = trace_graph
        self.summary_writer = summary_writer

    def _create_session(
        self,
        resources: ExitStack,
        name: str,
        output: RunOutput,
        summarize_every: int,
        start_position: int,
    ) -> ReportingSession[D, O]:
        writer = self.summary_writer
        if writer is not None:
            resources.callback(writer.flush)
        elif self.tensorboard:
            require_backend("torch", "tensorboard")
            from torch.utils.tensorboard import SummaryWriter

            writer = resources.enter_context(
                SummaryWriter(str(self.tblog_dir / name))
            )

        if writer is not None and self.metadata:
            writer.add_text(
                "run/config",
                json.dumps(self.metadata, indent=2, sort_keys=True),
                0,
            )
        return TorchReportingSession(
            self, name, output, summarize_every, start_position, writer=writer
        )


class TorchReportingSession[D: ObjectiveData, O](ReportingSession[D, O]):
    """Write a session's graph and scalar records."""

    def __init__(
        self,
        reporter: TorchReporter[D, O],
        name: str,
        output: RunOutput,
        summarize_every: int,
        start_position: int,
        *,
        writer: SummaryWriter | None,
    ) -> None:
        super().__init__(
            reporter, name, output, summarize_every, start_position
        )
        self.writer = writer
        self.trace_graph = reporter.trace_graph and name != "final"
        self._graph_written = False

    def observe_batch(self, batch: D, estimator: Estimator[D, Any]) -> None:
        if self.writer is None or not self.trace_graph or self._graph_written:
            return
        if not isinstance(estimator, TorchEstimator):
            raise TypeError(
                "TensorBoard graph tracing requires a TorchEstimator"
            )
        self.writer.add_graph(ModelWrapper(estimator), (batch,))
        self._graph_written = True

    def _write_tables(self, tables: Mapping[str, DataFrame]) -> None:
        writer = self.writer
        if writer is None:
            return
        prefix = "final/" if self.name == "final" else ""
        for group, table in tables.items():
            for step, row in table.iterrows():
                for name, value in row.dropna().items():
                    writer.add_scalar(
                        f"{prefix}{group}-{name}", value, int(cast(int, step))
                    )
        writer.flush()
