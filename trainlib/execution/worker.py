"""Spawn entry point and progress management for runs."""

import os
import signal
import traceback
from copy import deepcopy
from time import monotonic
from typing import Any
from pathlib import Path
from importlib import import_module
from threading import Lock, Thread
from collections.abc import Mapping, Sequence

from domainlib.console.streams import forward_output
from domainlib.console.messages import OutputLine
from domainlib.console.transport import Mailbox

from trainlib.console.output import RunProgress


class WorkerOutput:
    """Managed worker-wrapped run progress."""

    def __init__(self, config, directory, connection, log):
        self.name = config["name"]
        self.attempt = directory.name
        self.connection, self.log = connection, log
        self.mailbox = Mailbox()
        total = config.get("max_epochs", 0)
        horizon = min(total, config.get("stop_after_epochs", total))
        self.progress = RunProgress(max_epochs=total, horizon=horizon)
        self.started = monotonic()
        self.next_publish = 0.0
        self.outcome = None
        self.metric_updates: list[dict[str, Any]] = []
        self.metric_lock = Lock()
        self.sender = Thread(target=self._send, daemon=True)

    def __enter__(self):
        self.sender.start()
        self.publish(force=True)
        return self

    def __exit__(self, kind, error, tb):
        if error is not None:
            description = "".join(traceback.format_exception(kind, error, tb))
            self.log.write(description)
            self.outcome = {
                "error": description,
                "interrupted": not isinstance(error, Exception),
            }

        self.mailbox.close(self.snapshot(), interrupted=error is not None)
        self.sender.join()
        self.connection.close()

    def snapshot(self):
        return {"progress": deepcopy(self.progress), "outcome": self.outcome}

    def publish(self, *, force=False):
        now = monotonic()
        if force or now >= self.next_publish:
            self.next_publish = now + 0.1
            self.mailbox.update(self.snapshot())

    def _send(self):
        try:
            while True:
                packet = self.mailbox.receive()
                with self.metric_lock:
                    packet["metrics"] = self.metric_updates
                    self.metric_updates = []
                packet.update(name=self.name, attempt=self.attempt)
                self.connection.send(packet)
                if packet["close"]:
                    return
        except (OSError, EOFError):
            return

    def start_phase(self, label, total, *, name=""):
        self.progress.phase = label
        self.progress.count, self.progress.total = 0, total
        self.publish(force=True)

    def advance(self, loss=None, *, name=""):
        self.progress.count += 1
        self.publish()

    def training_progress(self, name, epoch, total, patience=None, stagnant=0):
        self.progress.epoch, self.progress.max_epochs = epoch, total
        self.progress.horizon = total
        if patience is not None:
            remaining = max(0, patience - stagnant)
            self.progress.horizon = min(total, epoch + remaining)

        if stagnant and epoch:
            self.progress.stagnant.add(epoch)

        self.publish(force=True)

    def summary(self, tables, title):
        """Experiment metric tables from completed scores."""

    def metrics(
        self, name: str, session: str, rows: Sequence[Mapping[str, Any]]
    ) -> None:
        """Provide epoch metrics."""
        with self.metric_lock:
            self.metric_updates.append(
                {"session": session, "rows": list(rows)}
            )

        self.publish(force=True)

    def message(self, message: str | OutputLine) -> None:
        text = message.text if isinstance(message, OutputLine) else message
        self.log.write(text + "\n")
        self.mailbox.message(message)

    def run_seconds(self, name):
        return monotonic() - self.started


def construct_run(config):
    """Resolve the importable Run type recorded in the given config."""
    module, name = config["run_type"].split(":", 1)
    cls = import_module(module)
    for part in name.split("."):
        cls = getattr(cls, part)
    return cls(config)


def execute_worker(config, directory, root, connection, options):
    """Construct, execute, and save a run in a spawned process."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    directory = Path(directory)
    threads = options["threads_per_worker"]
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    with (directory / "worker.log").open("w", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        output = WorkerOutput(config, directory, connection, log)

        try:
            with output, forward_output(output.message):
                signal.signal(signal.SIGTERM, interrupt_worker)
                _execute(config, directory, root, options, output)
                output.outcome = {"ok": True}
        except BaseException:
            # output context delivers the exception and final progress
            return


def interrupt_worker(signum, frame):
    """Unwind Python resources before forcing parent shutdown."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt("Run interrupted")


def _execute(config, directory, root, options, output):
    import torch

    torch.set_num_threads(options["threads_per_worker"])
    torch.set_num_interop_threads(1)
    for module in options["imports"]:
        import_module(module)

    from trainlib.run import RunStore
    from trainlib.execution.run import execute_run

    run = construct_run(config)
    records, scores = execute_run(
        run,
        directory,
        output,
        progress=options["progress"],
        console=options["console"],
    )
    RunStore(root).save(directory, records, scores)
