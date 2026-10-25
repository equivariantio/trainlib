"""Console layout checks independent of training."""

from io import StringIO

import pandas as pd
from rich.console import Console

from trainlib.utils.console import compact_table, ConsoleDisplay


def test_compact_metrics_keep_width_and_mark_omissions():
    stream = StringIO()
    console = Console(file=stream, width=45, force_terminal=False)
    frame = pd.DataFrame(
        {f"very_long_metric_name_{i}": [0.1234] for i in range(20)}
    )
    console.print(compact_table(frame, 45))
    assert "omitted" in stream.getvalue()
    assert all(len(line) <= 45 for line in stream.getvalue().splitlines())


def test_run_preview_retains_global_counts():
    stream = StringIO()
    display = ConsoleDisplay(
        mode="plain",
        preview=3,
        console=Console(file=stream, width=90),
    )
    display.set_runs(
        [{"name": f"run-{i}", "group": "model"} for i in range(100)]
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

    display.set_runs([{"name": "model-1", "group": "model"}])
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
        [{"name": "a", "group": "model"}, {"name": "b", "group": "model"}]
    )
    display.completed_scores("a", {"test": {"mse": 2.0}})
    display.status("a", "done")
    display.completed_scores("b", {"test": {"mse": 4.0}})
    display.status("b", "done")
    with display.console.capture() as capture:
        display.console.print(display.experiment_metrics())
    assert "model" in capture.get()
    assert "3" in capture.get()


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
