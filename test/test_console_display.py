"""Console layout checks independent of training."""

from io import StringIO

import pandas as pd
import pytest
from rich.console import Console
from domainlib.console import ProgressDisplay

from trainlib.utils.console import ConsoleDisplay
from trainlib.console.output import RunProgress
from trainlib.console.tables import compact_table
from trainlib.console.training import TrainingView


def test_compact_metrics_keep_width_and_mark_omissions():
    stream = StringIO()
    console = Console(file=stream, width=45, force_terminal=False)
    frame = pd.DataFrame(
        {f"very_long_metric_name_{i}": [0.1234] for i in range(20)}
    )
    console.print(compact_table(frame, 45))
    assert "omitted" in stream.getvalue()
    assert all(len(line) <= 45 for line in stream.getvalue().splitlines())


@pytest.mark.parametrize(
    "values",
    [[10.233, 1.11, 0.1444], [-10.233, 1.11, 0.1444, 2.0, float("nan")]],
)
def test_compact_metrics_align_decimal_points(values):
    stream = StringIO()
    console = Console(file=stream, width=60, force_terminal=False)
    frame = pd.DataFrame({"metric": values})
    console.print(compact_table(frame, 60, precision=5))
    rows = stream.getvalue().splitlines()[1:]

    decimals = [line.index(".") for line in rows if "." in line]
    assert len(decimals) == 3
    assert len(set(decimals)) == 1
    for line, value in zip(rows, values, strict=True):
        assert line.split()[-1] == f"{value:.5g}"


def test_run_preview_retains_global_counts():
    stream = StringIO()
    display = ConsoleDisplay(
        mode="plain",
        preview=3,
        console=Console(file=stream, width=90),
    )
    display.set_runs(
        [{"name": f"run-{i}", "variant": "model"} for i in range(100)]
    )
    display.status("run-0", "done")
    display.status("run-1", "running")
    stream.seek(0)
    stream.truncate()
    display.console.print(display.render())
    text = stream.getvalue()
    assert "1 / 100" in text
    assert "run-1" in text
    assert "run-99" not in text
    assert "1 / 100" in text
    assert "Experiment" in text


def test_standalone_and_experiment_share_run_view():
    stream = StringIO()
    display = ConsoleDisplay(
        mode="plain", console=Console(file=stream, width=90)
    )
    display.training_progress("model-1", 5, 10)
    display.start_phase("Epoch 5 | eval | val", None)
    display.console.print(display.run_view())
    standalone = stream.getvalue()
    assert "model-1" in standalone
    assert ">" not in standalone
    assert "." * 10 in standalone
    assert "Experiment" not in standalone

    display.set_runs([{"name": "model-1", "variant": "model"}])
    display.status("model-1", "running")
    display.training_progress("model-1", 5, 10)
    display.start_phase("Epoch 5 | eval | val", None)
    stream.seek(0)
    stream.truncate()
    display.console.print(display.run_view())
    assert stream.getvalue() == standalone

    stream.seek(0)
    stream.truncate()
    display.console.print(display.render())
    text = stream.getvalue()
    assert text.index("Experiment") < text.index("Groups") < text.index("Runs")


def test_experiment_metrics_average_completed_runs():
    display = ConsoleDisplay(
        mode="plain", console=Console(file=StringIO(), width=100)
    )
    display.set_runs(
        [{"name": "a", "variant": "model"}, {"name": "b", "variant": "model"}]
    )
    display.completed_scores("a", {"test": {"mse": 2.0}})
    display.status("a", "done")
    display.completed_scores("b", {"test": {"mse": 4.0}})
    display.status("b", "done")
    assert display.metric_frames["test"].loc["model", "mse"] == 3.0
    with display.console.capture() as capture:
        display.console.print(display.experiment_metrics())
    assert "model" in capture.get()
    assert "3" in capture.get()


def test_final_report_expands_groups_but_keeps_metrics_bounded():
    stream = StringIO()
    display = ConsoleDisplay(
        mode="plain", preview=3, console=Console(file=stream, width=100)
    )
    display.set_runs(
        [{"name": f"g{i}", "variant": f"g{i}"} for i in range(10)]
    )
    for i in range(10):
        display.completed_scores(f"g{i}", {"test": {"mse": float(i)}})
        display.status(f"g{i}", "done")
    stream.seek(0)
    stream.truncate()

    display.finish()
    display.report()

    groups, metrics = stream.getvalue().split("Final metrics", 1)
    assert "g0" in groups and "g9" in groups
    assert "g0" not in metrics and "g6" not in metrics
    assert all(f"g{i}" in metrics for i in range(7, 10))
    assert "7 completed groups" in metrics


def test_postprocessing_has_a_separate_timer(monkeypatch):
    import domainlib.console.tasks as tasks

    import trainlib.utils.console as console_module
    import trainlib.console.training as training

    now = [100.0]
    for module in (tasks, training, console_module):
        monkeypatch.setattr(module, "monotonic", lambda: now[0])
    stream = StringIO()
    console = Console(file=stream, width=100)
    display = ConsoleDisplay(mode="plain", console=console)
    with display:
        display.set_runs([{"name": "one"}])
        display.status("one", "done")
        now[0] += 5
    postprocessing = ProgressDisplay(
        title="Post-processing", mode="plain", console=console
    )
    with postprocessing, postprocessing.phase("Figures"):
        now[0] += 20

    assert display.session_elapsed == 5
    assert postprocessing.view.elapsed == 20
    text = stream.getvalue()
    assert text.index("Experiment completed") < text.index("Post-processing")
    assert "Post-processing completed" in text


def test_run_counter_is_not_ellipsized():
    display = ConsoleDisplay(
        mode="plain", console=Console(file=StringIO(), width=100)
    )
    display.training_progress("model", 100, 1000, 10, 3)
    display.start_phase("eval | val", None, name="model")
    with display.console.capture() as capture:
        display.console.print(display.run_view())
    assert "100 / 107" in capture.get()
    assert "eval | val" in capture.get()


@pytest.mark.parametrize("width", [60, 120])
def test_restore_completed_run_and_fixed_timer(monkeypatch, width):
    import trainlib.console.training as console_module

    now = [100.0]
    monkeypatch.setattr(console_module, "monotonic", lambda: now[0])
    display = ConsoleDisplay(
        mode="plain", console=Console(file=StringIO(), width=width)
    )
    display.set_runs([{"name": "past", "variant": "model"}])
    display.restore_run("past", 37, 65.0)
    now[0] += 20.0
    assert display.epochs["past"] == (37, 37)
    assert display.run_seconds("past") == 65.0
    with display.console.capture() as capture:
        display.console.print(display.run_view())
    text = capture.get()
    assert "37 / 37 (completed)" in text
    assert "1m 5s" in text


def test_run_timer_stops_on_completion(monkeypatch):
    import trainlib.console.training as console_module

    now = [10.0]
    monkeypatch.setattr(console_module, "monotonic", lambda: now[0])
    display = ConsoleDisplay(enabled=False)
    display.set_runs([{"name": "a"}])
    display.status("a", "running")
    now[0] = 14.0
    assert display.run_seconds("a") == 4.0
    display.status("a", "done")
    now[0] = 20.0
    assert display.run_seconds("a") == 4.0


def test_human_readable_timers():
    for seconds, expected in [
        (0, "0s"),
        (20, "20s"),
        (925, "15m 25s"),
        (4800, "1h 20m"),
        (3600, "1h"),
    ]:
        assert ConsoleDisplay._timer(seconds, True).plain == expected


def test_training_snapshot_preserves_metric_aggregation():
    console = Console(file=StringIO(), width=100)
    display = ConsoleDisplay(mode="plain", console=console)
    display.set_runs(
        [
            {"name": "a", "variant": "model"},
            {"name": "b", "variant": "model"},
        ]
    )
    display.completed_scores("a", {"test": {"mse": 2.0}})
    display.completed_scores("b", {"test": {"mse": 4.0}})
    view = TrainingView(console=console)
    view.restore(display.snapshot())
    assert view.metric_frames["test"].loc["model", "mse"] == 3.0


def test_standalone_tables_roundtrip_through_presentation_state():
    console = Console(file=StringIO(), width=100)
    display = ConsoleDisplay(mode="plain", console=console)
    frame = pd.DataFrame({"mse": [0.2, 0.1]}, index=[1, 2])
    frame.index.name = "epoch"
    display.summary({"val": frame}, "Validation")
    snapshot = display.snapshot()
    view = TrainingView(console=console)
    view.restore(snapshot)
    pd.testing.assert_frame_equal(view.tables["val"], frame)
    snapshot["tables"]["val"]["data"][0][0] = 99
    assert display.tables["val"].iloc[0, 0] == 0.2


def test_parallel_progress_preserves_other_rows_and_epoch_markers():
    display = ConsoleDisplay(enabled=False)
    display.set_runs([{"name": "a"}, {"name": "b"}])
    display.status("a", "running")
    display.status("b", "running")
    display.apply_progress("a", RunProgress(epoch=4, stagnant={1, 3}))
    display.apply_progress("b", RunProgress(epoch=2, stagnant={2}))
    assert display.epochs["a"][0] == 4
    assert display.stagnant == {"a": {1, 3}, "b": {2}}


def test_preview_uses_finish_order_and_limits_active_rows(monkeypatch):
    import trainlib.console.training as console_module

    now = [0.0]
    monkeypatch.setattr(console_module, "monotonic", lambda: now[0])
    display = ConsoleDisplay(enabled=False, preview=3)
    display.set_runs([{"name": str(i)} for i in range(7)])
    for i in (4, 3, 2, 1, 0):
        now[0] += 1
        display.status(str(i), "done")
    display.status("5", "running")
    assert display._run_rows() == [
        ("0", "done"),
        ("5", "running"),
        ("6", "queued"),
    ]
    for name in ("0", "1", "2", "3"):
        display.status(name, "running")
    assert len(display._run_rows()) == 3
    with display.console.capture() as capture:
        display.console.print(display.run_view())
    assert "2 other active runs" in capture.get()


def test_group_timer_merges_overlapping_intervals_and_restores_them():
    display = ConsoleDisplay(enabled=False)
    display.set_runs(
        [
            {"name": "a", "variant": "group"},
            {"name": "b", "variant": "group"},
        ]
    )
    display.restore_run("a", 2, 10, window=(100, 110))
    display.restore_run("b", 2, 10, window=(105, 115))
    assert display._group_seconds(["a", "b"]) == 15
    view = TrainingView(enabled=False)
    view.restore(display.snapshot())
    assert view._group_seconds(["a", "b"]) == 15
