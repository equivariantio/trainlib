"""Constructs for managing spawned run processes."""

from typing import Any
from pathlib import Path
from contextlib import ExitStack
from collections import deque
from dataclasses import replace, dataclass
from collections.abc import Callable, Sequence
from multiprocessing import get_context
from multiprocessing.process import BaseProcess
from multiprocessing.connection import wait, Connection

from domainlib.console.messages import OutputLine

from trainlib.run import Run, RunStore
from trainlib.record import RecordIndex
from trainlib.execution.run import write_progress
from trainlib.utils.console import ConsoleDisplay
from trainlib.utils.artifacts import read_records
from trainlib.execution.worker import execute_worker


@dataclass
class RunProcess:
    """Resource metadata for a Run attempt."""

    run: Run
    directory: Path
    resources: ExitStack
    process: BaseProcess
    connection: Connection
    outcome: dict[str, Any] | None = None
    pipe_closed: bool = False


def stop_process(process: BaseProcess) -> None:
    """Stop and join a child process before releasing attempt resources."""
    if process.pid is None:
        return

    if process.is_alive():
        process.terminate()

    process.join(timeout=2)
    if process.is_alive():
        process.kill()
        process.join()


class ProcessRuns:
    """Manager for run dispatch and outcome handling in a parent process."""

    def __init__(
        self,
        store: RunStore,
        output: ConsoleDisplay,
        write_run: Callable[[RecordIndex, Path], None],
        *,
        load_records: Callable[..., RecordIndex] = read_records,
        max_workers: int,
        options: dict[str, Any],
        continue_on_error: bool,
    ) -> None:
        self.store, self.output = store, output
        self.write_run = write_run
        self.load_records = load_records
        self.max_workers, self.options = max_workers, options
        self.continue_on_error = continue_on_error
        self.context = get_context("spawn")
        self.active: dict[str, RunProcess] = {}
        self.completed: list[str] = []
        self.failures: dict[str, str] = {}
        self.first_error: Exception | None = None

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        self._abort()

    def run(self, runs: Sequence[Run]) -> dict[str, Any]:
        pending = deque(runs)
        while pending or self.active:
            self._dispatch(pending)
            if not self.active:
                break
            self._poll()

        if self.first_error is not None:
            raise self.first_error

        return {"completed": self.completed, "failures": self.failures}

    def _dispatch(self, pending) -> None:
        while pending and len(self.active) < self.max_workers:
            if self.first_error is not None:
                return

            run = pending.popleft()
            try:
                job = self._start(run)
            except Exception as error:
                self._failed(run, error)
                continue

            self.active[run.config["name"]] = job
            self.output.status(run.config["name"], "running")
            self.output.start_phase(
                "starting worker", None, name=run.config["name"]
            )

    def _start(self, run: Run) -> RunProcess:
        with ExitStack() as resources:
            directory = resources.enter_context(self.store.attempt(run.config))
            reader, writer = self.context.Pipe(duplex=False)
            resources.callback(reader.close)
            resources.callback(writer.close)
            arguments = (
                run.config,
                directory,
                self.store.output,
                writer,
                self.options,
            )
            process = self.context.Process(
                target=execute_worker,
                args=arguments,
                daemon=False,
            )
            resources.callback(process.close)
            resources.callback(stop_process, process)
            process.start()
            writer.close()

            return RunProcess(
                run,
                directory,
                resources.pop_all(),
                process,
                reader,
            )

    def _poll(self) -> None:
        readers = [
            job.connection
            for job in self.active.values()
            if not job.pipe_closed
        ]
        sentinels = [j.process.sentinel for j in self.active.values()]
        ready = wait(readers + sentinels, timeout=0.1)

        for job in list(self.active.values()):
            if job.connection in ready:
                self._receive(job)

            if job.process.sentinel in ready:
                self._drain(job)
                self._finish(job)

    def _receive(self, job: RunProcess) -> None:
        try:
            packet = job.connection.recv()
        except (EOFError, OSError):
            job.pipe_closed = True
            return

        spec = job.run.config
        identity = (packet["name"], packet["attempt"])
        if identity != (spec["name"], job.directory.name):
            raise ValueError("Worker progress belongs to another run attempt")

        state = packet["state"]
        for update in packet.get("metrics", []):
            self.output.metrics(
                spec["name"], update["session"], update["rows"]
            )
        if state is not None:
            self.output.apply_progress(spec["name"], state["progress"])
            job.outcome = state["outcome"]

        for message in packet["messages"]:
            prefix = f"{spec['name']}: "
            self.output.message(
                replace(message, text=prefix + message.text)
                if isinstance(message, OutputLine)
                else prefix + message
            )

    def _drain(self, job: RunProcess) -> None:
        while not job.pipe_closed and job.connection.poll():
            self._receive(job)

    def _finish(self, job: RunProcess) -> None:
        name = job.run.config["name"]
        try:
            with job.resources:
                self._check_outcome(job)
                self._write_result(job)
        except Exception as error:
            self._failed(job.run, error)
        except BaseException:
            self.output.status(name, "interrupted")
            raise
        else:
            self.completed.append(self.store.run_key(job.run.config))
            scores = self.store.result(job.run.config) or {}
            self.output.completed_scores(name, scores)
            self.output.status(name, "done")
        finally:
            del self.active[name]

    def _check_outcome(self, job: RunProcess) -> None:
        job.process.join()
        if job.process.exitcode != 0:
            log = job.directory / "worker.log"
            raise RuntimeError(
                f"Worker exited with code {job.process.exitcode}. See {log}"
            )

        if job.outcome is None:
            raise RuntimeError("Worker exited without delivering an outcome")

        if "error" in job.outcome:
            if job.outcome.get("interrupted"):
                raise KeyboardInterrupt(job.outcome["error"])
            raise RuntimeError(job.outcome["error"])

        if not job.outcome.get("ok"):
            raise RuntimeError("Worker returned an invalid outcome")

    def _write_result(self, job: RunProcess) -> None:
        name = job.run.config["name"]
        self.output.start_phase("writing reports", None, name=name)
        records = self.load_records(
            job.directory / "records.json", job.run.channels()
        )
        self.write_run(records, job.directory)
        write_progress(
            job.directory,
            records,
            self.output.run_seconds(name),
            self.output.run_window(name),
        )

    def _failed(self, run: Run, error: Exception) -> None:
        self.failures[self.store.run_key(run.config)] = str(error)
        if not self.continue_on_error:
            self.first_error = self.first_error or error

        self.output.status(run.config["name"], "failed")
        if self.options["console"]:
            self.output.message(f"{run.config['name']}: {error}")

    def _abort(self) -> None:
        jobs = list(self.active.values())
        with ExitStack() as cleanup:
            for job in jobs:
                interruption = KeyboardInterrupt("Experiment interrupted")
                cleanup.callback(
                    job.resources.__exit__,
                    KeyboardInterrupt,
                    interruption,
                    None,
                )
                if job.process.is_alive():
                    job.process.terminate()
                self.output.status(job.run.config["name"], "interrupted")
        self.active.clear()
