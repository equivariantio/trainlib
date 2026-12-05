"""Persistent progress, epoch measurements, and output history."""

import json
from pathlib import Path

from domainlib.console.messages import OutputLine

from trainlib.utils.console import ConsoleDisplay
from trainlib.utils.progress import ProgressWriter


def test_chunks_keep_history_beyond_console_tail(tmp_path: Path) -> None:
    writer = ProgressWriter(tmp_path)
    for index in range(300):
        writer.message(f"line {index}")
    writer.start()
    writer.close(interrupted=False)

    state = json.loads((tmp_path / "state.json").read_text())
    assert state["ended_at"] is not None
    assert state["history"]["chunks"] == 2
    assert len(state["recent"]) == 100
    events = [
        json.loads(line)
        for path in sorted((tmp_path / writer.session).glob("events-*.jsonl"))
        for line in path.read_text().splitlines()
    ]
    assert len(events) == 300
    assert [event["sequence"] for event in events] == list(range(1, 301))


def test_pending_stream_replacements_and_metric_snapshots(
    tmp_path: Path,
) -> None:
    writer = ProgressWriter(tmp_path)
    writer.message(OutputLine("step 1", "a", False))
    writer.message(OutputLine("step 2", "a", False))
    writer.message(OutputLine("other stream", "b", False))
    writer.message(OutputLine("finished", "a", True))
    writer.event(
        "metrics",
        run="model/7",
        session="train",
        rows=[{"group": "val", "epoch": 1, "values": {"loss.loss_0": 2.0}}],
    )
    writer.start()
    writer.close(interrupted=True)

    state = json.loads((tmp_path / "state.json").read_text())
    assert state["interrupted"]
    assert [row["text"] for row in state["recent"]] == ["finished"]
    assert [row["text"] for row in state["streams"]] == ["other stream"]
    metrics = json.loads((tmp_path / state["metrics"]["model/7"]).read_text())
    assert metrics[0]["values"] == {"loss.loss_0": 2.0}


def test_plain_experiment_capture_preserves_stdout(
    tmp_path: Path, capsys
) -> None:
    with ConsoleDisplay(
        enabled=False, progress_path=tmp_path, final_report=False
    ) as output:
        output.set_runs([{"name": "model/7", "run_group": "model", "seed": 7}])
        output.status("model/7", "running")
        print("captured output")
        output.metrics(
            "model/7",
            "train",
            [{"group": "train", "epoch": 1, "values": {"loss.loss_0": 1.0}}],
        )
        output.status("model/7", "done")

    assert "captured output" in capsys.readouterr().out
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["runs"]["model/7"]["status"] == "done"
    assert "captured output" in [row["text"] for row in state["recent"]]
