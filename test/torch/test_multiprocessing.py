"""Spawned run isolation, parent finalization, and concurrent progress."""

import os
import json
import random
import multiprocessing
from time import time, sleep, monotonic
from pathlib import Path

import torch
import pytest

from trainlib.run import Run, RunStore
from trainlib.record import RecordIndex
from trainlib.channel import Channel
from trainlib.run_group import RunGroup
from trainlib.run_groups import MultiprocessingRunGroup
from trainlib.utils.console import ConsoleDisplay
from trainlib.utils.artifacts import write_json
from trainlib.backends.torch.session import (
    seed_torch,
    configure_worker_threads,
)


class ScalarChannel(Channel[float, float]):
    name = "scalar"


class ProcessProbe(Run):
    @classmethod
    def configure_worker(cls, threads: int) -> None:
        configure_worker_threads(threads)

    def seed_backend(self, seed: int) -> None:
        seed_torch(seed)

    def channels(self):
        return [ScalarChannel]

    def execute(self, directory, *, output, **kwargs):
        started = time()
        self.wait_for_peer()
        if self.config.get("crash"):
            os._exit(7)
        if self.config.get("fail"):
            raise ValueError("worker failure")

        for epoch in range(1, 5):
            output.start_phase("train", 3)
            for _ in range(3):
                output.advance()
            output.training_progress(
                self.config["name"],
                epoch,
                8,
                3,
                epoch % 3,
            )
            sleep(self.config.get("delay", 0.01))

        records = RecordIndex(channels=self.channels())
        records.add(
            ScalarChannel, 1.0, session="train", group="train", epoch=4
        )
        records.add(ScalarChannel, 1.0, session="final", group="test", epoch=0)
        write_json(
            directory / "probe.json",
            {
                "pid": os.getpid(),
                "started": started,
                "finished": time(),
                "threads": torch.get_num_threads(),
            },
        )
        return records, {
            "test": {
                "python_draw": random.random(),
                "torch_draw": float(torch.rand(())),
            }
        }

    def wait_for_peer(self):
        barrier = self.config.get("barrier")
        if barrier is None:
            return
        path = Path(barrier)
        path.mkdir(exist_ok=True)
        (path / str(os.getpid())).touch()
        deadline = monotonic() + 30
        while len(list(path.iterdir())) < 2:
            if monotonic() >= deadline:
                raise TimeoutError("Worker peer did not start")
            sleep(0.01)


def execute(group, store, runs, *, writer=None, resume=False, **kwargs):
    specs = [run.config for run in runs]
    output = ConsoleDisplay(enabled=False)
    output.set_runs(specs)
    writer = writer or (lambda records, directory: None)
    with store.session(specs, resume=resume), output:
        result = group.execute(
            runs,
            store,
            output=output,
            write_run=writer,
            **kwargs,
        )
    return result, output


def test_processes_overlap_and_preserve_seeds_resume_and_callbacks(tmp_path):
    group = MultiprocessingRunGroup(
        ProcessProbe,
        {"a": {}, "b": {}},
        max_workers=2,
        common={"barrier": str(tmp_path / "barrier")},
    )
    runs = group.expand("probe", {"seed": [7]})
    store = RunStore(tmp_path / "parallel")
    writer_pids = []

    def writer(records, directory):
        writer_pids.append(os.getpid())
        assert len(records) == 2

    result, output = execute(group, store, runs, writer=writer)
    directories = [store.attempt_directory(run.config) for run in runs]
    probes = [json.loads((d / "probe.json").read_text()) for d in directories]
    assert len(result["completed"]) == 2 and not result["failures"]
    assert len({probe["pid"] for probe in probes}) == 2
    assert probes[0]["started"] < probes[1]["finished"]
    assert probes[1]["started"] < probes[0]["finished"]
    assert all(probe["threads"] == 1 for probe in probes)
    assert writer_pids == [os.getpid(), os.getpid()]
    assert all(
        output.stagnant[run.config["name"]] == {1, 2, 4} for run in runs
    )

    serial = RunGroup(ProcessProbe)
    serial_runs = serial.expand("serial", {"seed": [7]})
    serial_store = RunStore(tmp_path / "serial")
    execute(serial, serial_store, serial_runs)
    expected = serial_store.result(serial_runs[0].config)
    assert all(store.result(run.config) == expected for run in runs)

    execute(group, store, runs, writer=writer, resume=True)
    assert writer_pids == [os.getpid(), os.getpid()]
    assert directories == [store.attempt_directory(run.config) for run in runs]


@pytest.mark.parametrize("failure", ["fail", "crash"])
def test_worker_failures_keep_successful_attempts(tmp_path, failure):
    group = MultiprocessingRunGroup(
        ProcessProbe,
        {"broken": {failure: True}, "ok": {}},
        max_workers=2,
    )
    runs = group.expand("probe")
    store = RunStore(tmp_path)
    result, _ = execute(group, store, runs, continue_on_error=True)
    assert len(result["completed"]) == len(result["failures"]) == 1
    assert store.status(runs[0].config)[0] == "failed"
    assert store.result(runs[1].config) is not None


def test_fail_fast_finishes_active_runs_and_leaves_pending_runs(tmp_path):
    group = MultiprocessingRunGroup(
        ProcessProbe,
        {"broken": {"fail": True}, "active": {"delay": 0.1}, "pending": {}},
        common={"barrier": str(tmp_path / "barrier")},
        max_workers=2,
    )
    runs = group.expand("probe")
    store = RunStore(tmp_path / "experiment")
    with pytest.raises(RuntimeError, match="worker failure"):
        execute(group, store, runs)
    assert store.status(runs[1].config)[0] == "complete"
    assert store.status(runs[2].config) is None


def test_reporting_failure_is_retried_on_resume(tmp_path):
    group = MultiprocessingRunGroup(ProcessProbe, max_workers=1)
    runs = group.expand("probe")
    store = RunStore(tmp_path)

    def broken_report(records, directory):
        raise ValueError("report failure")

    result, _ = execute(
        group,
        store,
        runs,
        writer=broken_report,
        continue_on_error=True,
    )
    assert len(result["failures"]) == 1
    assert store.result(runs[0].config) is None
    execute(group, store, runs, resume=True)
    assert store.result(runs[0].config) is not None


def test_interrupt_joins_workers_and_releases_session_lock(tmp_path):
    class InterruptingDisplay(ConsoleDisplay):
        def apply_progress(self, name, progress):
            raise KeyboardInterrupt

    group = MultiprocessingRunGroup(
        ProcessProbe,
        {"a": {}, "b": {}},
        max_workers=2,
    )
    runs = group.expand("probe")
    store = RunStore(tmp_path)
    output = InterruptingDisplay(enabled=False)
    output.set_runs([run.config for run in runs])
    previous = {process.pid for process in multiprocessing.active_children()}
    with (
        pytest.raises(KeyboardInterrupt),
        store.session([r.config for r in runs]),
    ):
        group.execute(runs, store, output=output, write_run=lambda *_: None)
    assert all(store.status(run.config)[0] == "interrupted" for run in runs)
    assert {p.pid for p in multiprocessing.active_children()} <= previous
    assert not (tmp_path / ".experiment.lock").exists()


def test_forwarded_worker_lines_keep_identity_and_bounded_history(tmp_path):
    from io import StringIO
    from types import SimpleNamespace

    from rich.console import Console
    from domainlib.console.messages import OutputLine, OutputBuffer

    from trainlib.execution.process import ProcessRuns

    buffer = OutputBuffer(limit=2)
    output = SimpleNamespace(message=buffer.append)
    executor = ProcessRuns.__new__(ProcessRuns)
    executor.output, executor.options = output, {"console": True}

    def receive(name, line):
        packet = {
            "name": name,
            "attempt": "attempt",
            "state": None,
            "messages": [line],
        }
        job = SimpleNamespace(
            run=SimpleNamespace(config={"name": name}),
            directory=tmp_path / "attempt",
            connection=SimpleNamespace(recv=lambda: packet),
        )
        executor._receive(job)

    receive("first", OutputLine("10%", "first-stderr", False))
    receive("second", OutputLine("20%", "second-stderr", False))
    receive("first", OutputLine("90%", "first-stderr", False))
    assert [line.text for line in buffer.lines] == [
        "first: 90%",
        "second: 20%",
    ]
    assert buffer.lines[0].source == "first-stderr"
    receive("second", "warning")
    assert [line.text for line in buffer.lines] == [
        "second: 20%",
        "second: warning",
    ]
    stream = StringIO()
    Console(file=stream, width=40).print(buffer.render())
    assert "first: 90%" not in stream.getvalue()
