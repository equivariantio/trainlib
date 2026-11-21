from io import StringIO
from pathlib import Path

import torch
import pytest
from rich.console import Console
from domainlib.console import ProgressDisplay
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)

from trainlib.run import Run
from trainlib.record import RecordIndex
from trainlib.plotter import Plotter
from trainlib.channels import LossChannel
from trainlib.reporter import Reporter
from trainlib.run_group import RunGroup
from trainlib.tabulator import Tabulator
from trainlib.experiment import Experiment
from trainlib.estimators.mlp import MLP


class ReportRun(Run):
    def execute(
        self,
        directory,
        *,
        environment,
        observations,
        progress,
        console,
        output,
    ):
        return RecordIndex(), {"test": {"mse": 1.0}}


@pytest.mark.filterwarnings(
    r"ignore:`torch\.jit\.trace(_method)?` is deprecated:"
    r"FutureWarning:torch\.jit\._trace"
)
def test_tensorboard_traces_model_and_writes_new_records(
    tmp_path: Path,
) -> None:
    records = RecordIndex()
    records.add(
        LossChannel, ((9.0, 1.0),), session="train", group="val", epoch=1
    )
    reporter = Reporter(
        progress=False, console=False, tensorboard=False, trace_graph=True
    )
    model = MLP(input_dim=1, output_dim=1, verbose=False)
    batch = {"inputs": torch.ones(2, 1), "labels": torch.zeros(2, 1)}

    with (
        SummaryWriter(str(tmp_path)) as writer,
        reporter.session(
            "train", summary_writer=writer, start_position=len(records)
        ) as session,
    ):
        session.trace(model, batch)
        records.add(
            LossChannel, ((6.0, 2.0),), session="train", group="val", epoch=2
        )
        session.summarize(2, records)
        session.summarize(2, records)

    events = EventAccumulator(str(tmp_path)).Reload()
    assert events.Graph().node
    scalars = events.Scalars("val-loss.loss_0")
    assert [(event.step, event.value) for event in scalars] == [(2, 3.0)]


def test_custom_processors_receive_run_and_summary_calls(tmp_path):
    calls = []

    class Tables(Tabulator):
        def write_run(self, output):
            calls.append("tables-run")

        def write_summary(self, summary, output):
            assert summary
            calls.append("tables-summary")

        def write_publication(self, summary, output, **kwargs):
            calls.append("publication")

    class Figures(Plotter):
        def write_run(self, output):
            calls.append("plots-run")

        def write_summary(self, summary, output):
            assert not len(self.record_index)
            calls.append("plots-summary")

    experiment = Experiment(
        tmp_path / "experiment",
        {"reports": RunGroup(ReportRun, {"one": {}})},
        plotter_cls=Figures,
        tabulator_cls=Tables,
    )
    experiment.run(analyze=False, progress=False, console=False)
    assert calls == ["tables-run", "plots-run"]
    calls.clear()
    experiment.analyze(publication={}, resamples=10)
    assert calls == [
        "tables-summary",
        "publication",
        "tables-run",
        "plots-run",
        "plots-summary",
        "plots-summary",
    ]
    calls.clear()
    experiment.analyze(plots=False, resamples=10)
    assert calls == ["tables-summary", "tables-run"]


def test_comparison_hook_receives_group_and_experiment_selections(
    tmp_path, monkeypatch
):
    import trainlib.experiment as experiment_module

    selections = []
    displays = []

    class Progress(ProgressDisplay):
        def __init__(self, **kwargs):
            super().__init__(console=Console(file=StringIO()), **kwargs)
            displays.append(self)

    monkeypatch.setattr(experiment_module, "ProgressDisplay", Progress)

    class Figures(Plotter):
        def write_run(self, output):
            pass

        def write_summary(self, summary, output):
            pass

        def comparison_runs(self, runs):
            return tuple(runs)

        def write_comparison(self, runs, load_records, output):
            current = list(displays[-1].view.tasks.values())[-1]
            assert current.total == len(runs)
            assert current.completed == 0
            for name in runs:
                assert isinstance(load_records(name), RecordIndex)
            selections.append((set(runs), output))

    experiment = Experiment(
        tmp_path,
        {
            "first": RunGroup(ReportRun, {"one": {}}),
            "second": RunGroup(ReportRun, {"two": {}}),
        },
        plotter_cls=Figures,
    )
    experiment.run(analyze=False, progress=False, console=False)
    experiment.analyze(resamples=10, regenerate_runs=False, progress=False)
    assert [names for names, _ in selections] == [
        {"first/one-0", "second/two-0"},
        {"first/one-0"},
        {"second/two-0"},
    ]
    assert selections[1][1] == tmp_path / "analysis/run-groups/first"
    (display,) = displays
    tasks = list(display.view.tasks.values())
    assert all(task.status == "done" for task in tasks)
    loaded = next(task for task in tasks if task.label == "Loading results")
    assert loaded.completed == loaded.total == 2
    comparisons = [
        task for task in tasks if task.label == "Comparison figures"
    ]
    assert [task.completed for task in comparisons] == [2, 1, 1]
    assert [task.total for task in comparisons] == [2, 1, 1]
    groups = next(task for task in tasks if task.label == "Run-group figures")
    assert groups.completed == groups.total == 2
    assert not display.session.active


def test_analysis_failure_closes_progress_without_reporting_success(
    tmp_path, monkeypatch
):
    import trainlib.experiment as experiment_module

    stream, displays = StringIO(), []

    class Progress(ProgressDisplay):
        def __init__(self, **kwargs):
            super().__init__(console=Console(file=stream), **kwargs)
            displays.append(self)

    class BrokenTables(Tabulator):
        def write_summary(self, summary, output):
            raise OSError("report write failed")

    monkeypatch.setattr(experiment_module, "ProgressDisplay", Progress)
    experiment = Experiment(
        tmp_path,
        {"reports": RunGroup(ReportRun, {"one": {}})},
        tabulator_cls=BrokenTables,
    )
    experiment.run(analyze=False, progress=False, console=False)
    with pytest.raises(OSError, match="report write failed"):
        experiment.analyze(
            plots=False, regenerate_runs=False, display="plain", resamples=10
        )

    (display,) = displays
    assert not display.session.active
    assert list(display.view.tasks.values())[-1].status == "failed"
    assert "Post-processing interrupted" in stream.getvalue()
    assert "Post-processing completed" not in stream.getvalue()
