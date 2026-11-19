"""RunGroup execution for parallel processing."""

from typing import Any
from pathlib import Path
from collections.abc import Mapping, Callable, Sequence

from trainlib.run import Run, RunStore, RunConfig
from trainlib.record import RecordIndex
from trainlib.run_group import RunGroup
from trainlib.utils.console import ConsoleDisplay
from trainlib.utils.artifacts import read_records
from trainlib.execution.process import ProcessRuns


class MultiprocessingRunGroup[C: RunConfig](RunGroup[C]):
    """RunGroup for executing run variants and seeds in isolated processes."""

    def __init__(
        self,
        run_cls: type[Run[C]],
        variants: Mapping[str, C] | None = None,
        *,
        max_workers: int = 2,
        threads_per_worker: int = 1,
        imports: Sequence[str] = (),
        **kwargs,
    ) -> None:
        super().__init__(run_cls, variants, **kwargs)

        for value in (max_workers, threads_per_worker):
            if type(value) is not int or value < 1:
                raise ValueError(
                    "Worker and thread counts must be positive integers"
                )

        if isinstance(imports, str) or not isinstance(imports, Sequence):
            raise ValueError("Imports must be a sequence of module names")

        invalid = (
            not isinstance(module, str) or not module for module in imports
        )
        if any(invalid):
            raise ValueError("Imports must be a sequence of module names")

        self.max_workers = max_workers
        self.threads_per_worker = threads_per_worker
        self.imports = tuple(imports)

    def execute(
        self,
        runs: Sequence[Run[C]],
        store: RunStore,
        *,
        output: ConsoleDisplay,
        write_run: Callable[[RecordIndex, Path], None],
        load_records: Callable[..., RecordIndex] = read_records,
        progress: bool = True,
        console: bool = True,
        continue_on_error: bool = False,
    ) -> dict[str, Any]:
        """Manage pending runs in parallel processes.

        Any previously completed runs are restored first, and pending run
        variants are queued for execution with the worker pool.
        """
        names = [run.config["name"] for run in runs]
        if len(names) != len(set(names)):
            raise ValueError("Run names must be unique")

        completed, pending = [], []
        for run in runs:
            if self.restore(run, store, output):
                completed.append(store.run_key(run.config))
            else:
                self._check_importable(run)
                pending.append(run)

        options = {
            "threads_per_worker": self.threads_per_worker,
            "imports": self.imports,
            "progress": progress,
            "console": console,
        }
        with ProcessRuns(
            store,
            output,
            write_run,
            load_records=load_records,
            max_workers=self.max_workers,
            options=options,
            continue_on_error=continue_on_error,
        ) as executor:
            result = executor.run(pending)

        finished = set(completed + result["completed"])
        result["completed"] = [
            store.run_key(run.config)
            for run in runs
            if store.run_key(run.config) in finished
        ]

        return result

    @staticmethod
    def _check_importable(run: Run) -> None:
        module, name = run.config["run_type"].split(":", 1)
        if module in {"__main__", "__mp_main__"} or "<locals>" in name:
            raise ValueError(
                "Multiprocessing Run classes must be defined "
                "in importable modules"
            )
