"""
Sequential, restartable experiments built around independent Trainer runs.

A run is one method/configuration and seed. Data preparation, evaluation
semantics and interpretation of Measure observations are workflow hooks, not
assumptions about tensor shapes or losses. This module does not depend on
exp.xfm.
"""

import json
import math
import time
import hashlib
from abc import ABC, abstractmethod
from uuid import uuid4
from typing import Any
from pathlib import Path
from weakref import WeakSet
from dataclasses import field, asdict, dataclass
from collections.abc import Mapping, Iterable, Sequence

from trainlib.record import Record, RecordIndex, ScalarRecord
from trainlib.trainer import Trainer
from trainlib.reporter import Reporter
from trainlib.objective import ObjectiveKwargs
from trainlib.dataloader import DataLoader
from trainlib.utils.plot import plot_run_summary
from trainlib.utils.tables import write_summary, write_publication_table
from trainlib.utils.session import seed_all_backends
from trainlib.utils.artifacts import (
    read_json,
    write_json,
    read_records,
    write_records,
    exclusive_directory,
)
from trainlib.utils.statistics import summarize


@dataclass(frozen=True)
class RunSpec:
    """
    Immutable logical identity; config must contain resolved JSON values.

    Use distinct method names for different hyperparameter configurations.
    Include dataset fingerprints and implementation versions in config/metadata
    when they affect comparability; Python callback code cannot be
    fingerprinted reliably by the experiment runner.
    """

    method: str
    seed: int
    config: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.method, str)
            or not self.method
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**32
        ):
            raise ValueError(
                "Require a nonempty method and a seed in [0, 2**32)"
            )
        # Validate JSON now; Experiment takes its own detached snapshot.
        json.dumps(dict(self.config), allow_nan=False)

    @property
    def key(self) -> str:
        digest = hashlib.sha256(self.method.encode()).hexdigest()[:16]
        return f"{digest}-seed-{self.seed}"

    def payload(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "seed": self.seed,
            "config": dict(self.config),
        }


@dataclass(frozen=True)
class RunContext:
    spec: RunSpec
    directory: Path
    previous_attempt: Path | None = None


@dataclass(frozen=True)
class TrainOptions:
    max_epochs: int = 10
    stop_after_epochs: int = 5
    summarize_every: int = 1
    chkpt_every: int = 1
    restore_best: bool = True


@dataclass
class TrainingRun[Kw: ObjectiveKwargs, O]:
    """Fresh objective objects and deferred loaders for one run.

    Additional test/bank/simulator data can live in a workflow-derived subclass
    or be obtained from the context. They need not become optimization batches.
    """

    trainer: Trainer[Any, Kw, O]
    train_loader: DataLoader[Any, Kw]
    val_loader: DataLoader[Any, Kw] | None = None
    aux_loaders: list[DataLoader[Any, Kw]] | None = None
    options: TrainOptions = field(default_factory=TrainOptions)
    reporter: Reporter[Kw, O] | None = None


@dataclass(frozen=True)
class Score:
    """One final scalar per scope/metric/run, not a batch observation."""

    scope: str
    metric: str
    value: float

    def __post_init__(self) -> None:
        if not self.scope or not self.metric or not math.isfinite(self.value):
            raise ValueError("Scores require names and a finite value")


class Experiment[Kw: ObjectiveKwargs, O](ABC):
    """Build, train, evaluate and analyze a method-by-seed collection.

    Resume skips complete runs. Unfinished runs restart in new attempt folders;
    previous checkpoints remain available through RunContext.previous_attempt.
    Automatic mid-epoch replay is deliberately not claimed. Runs are sequential
    because objective construction and RNG state are process-local.
    """

    def __init__(
        self,
        output: str | Path,
        runs: Sequence[RunSpec],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.output = Path(output).resolve()
        self._specs = json.loads(
            json.dumps(
                [r.payload() for r in runs],
                allow_nan=False,
            )
        )
        keys = [r.key for r in self.runs]
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("Provide unique method/seed runs")
        self.metadata = json.loads(
            json.dumps(dict(metadata or {}), allow_nan=False)
        )
        self._trainers: WeakSet[Trainer[Any, Kw, O]] = WeakSet()

    @property
    def runs(self) -> tuple[RunSpec, ...]:
        # No caller can mutate the stored config through a returned RunSpec.
        return tuple(RunSpec(**p) for p in json.loads(json.dumps(self._specs)))

    @abstractmethod
    def build(self, context: RunContext) -> TrainingRun[Kw, O]:
        """Create fresh models, objectives and loaders after seeding."""
        ...

    @abstractmethod
    def evaluate(
        self, context: RunContext, run: TrainingRun[Kw, O]
    ) -> Iterable[Score]:
        """Evaluate the returned model (best restored by default).

        Explicitly choose held-out data and aggregation. Training records may
        describe earlier weights and must not silently stand in for final test
        evaluation. No grad/mode assumptions are imposed on arbitrary workflows.
        """
        ...

    def artifacts(self, context: RunContext, run: TrainingRun[Kw, O]) -> None:
        """Optional per-run figures/tables via Plotter or Tabulator."""

    def encode_observation(self, observation: O) -> Any:
        """Override for tensors/dataclasses; default observations must be JSON.

        Encoding must retain enough information for decode_observation. Scalar
        records use their own lossless metadata/value representation.
        """

        return observation

    def decode_observation(self, payload: Any) -> O:
        """Inverse of encode_observation for offline analysis."""

        return payload

    def _manifest(self, resume: bool) -> None:
        path = self.output / "experiment.json"
        expected = {
            "schema": 1,
            "metadata": self.metadata,
            "runs": {r.key: r.payload() for r in self.runs},
        }

        if path.exists():
            if not resume:
                raise FileExistsError("Experiment exists; use resume=True")

            saved = read_json(path)
            if saved.get("schema") != 1 or saved["metadata"] != self.metadata:
                raise ValueError("Experiment metadata differs")

            for key, spec in saved["runs"].items():
                if expected["runs"].get(key) != spec:
                    raise ValueError(
                        "Resume must retain all existing runs unchanged"
                    )
        elif any(p.name != ".experiment.lock" for p in self.output.iterdir()):
            raise FileExistsError(
                "A new experiment requires an empty directory"
            )

        write_json(path, expected)

    def run(
        self,
        *,
        resume: bool = False,
        continue_on_error: bool = False,
        analyze: bool = True,
    ) -> dict[str, Any]:
        """Execute runs; optionally export strict complete-run summaries.

        Extending the run list is allowed on resume, but changing an existing
        run is not. Failed runs do not enter summary statistics. With
        continue_on_error=True the returned status lists failures and automatic
        analysis explicitly allows a partial experiment.
        """

        with exclusive_directory(self.output):
            self._manifest(resume)
            failures = {}
            completed = []

            for spec in self.runs:
                folder = self.output / "runs" / spec.key
                status_path = folder / "status.json"
                status = read_json(status_path) if status_path.exists() else {}
                if status.get("state") == "complete":
                    self._result(
                        spec
                    )  # verify required artifacts before skipping
                    completed.append(spec.key)
                    continue

                previous = folder / status["attempt"] if status else None
                attempt = f"attempt-{time.time_ns()}-{uuid4().hex[:8]}"
                context = RunContext(spec, folder / attempt, previous)
                context.directory.mkdir(parents=True)
                write_json(context.directory / "config.json", spec.payload())
                write_json(status_path, dict(state="running", attempt=attempt))

                try:
                    seed_all_backends(spec.seed)
                    self._execute(context)
                except (Exception, KeyboardInterrupt) as error:
                    write_json(
                        status_path,
                        {
                            "state": "interrupted"
                            if isinstance(error, KeyboardInterrupt)
                            else "failed",
                            "attempt": attempt,
                            "error": f"{type(error).__name__}: {error}",
                        },
                    )
                    failures[spec.key] = str(error)
                    if (
                        isinstance(error, KeyboardInterrupt)
                        or not continue_on_error
                    ):
                        raise
                else:
                    write_json(
                        status_path, dict(state="complete", attempt=attempt)
                    )
                    completed.append(spec.key)

            result = {"completed": completed, "failures": failures}
            if analyze and completed:
                result["summary"] = self.analyze(allow_partial=bool(failures))

            return result

    def _execute(self, context: RunContext) -> None:
        run = self.build(context)
        trainer = run.trainer

        if trainer in self._trainers:
            raise ValueError(
                "Each independent run must construct a fresh Trainer"
            )

        self._trainers.add(trainer)
        write_json(
            context.directory / "training.json",
            {
                "options": asdict(run.options),
                "device": trainer.device,
                "estimator": f"{type(trainer.estimator).__module__}.{type(trainer.estimator).__qualname__}",
                "loss": f"{type(trainer.loss).__module__}.{type(trainer.loss).__qualname__}",
                "optimizer": f"{type(trainer.optimizer).__module__}.{type(trainer.optimizer).__qualname__}",
            },
        )

        trainer.chkpt_dir = context.directory / "checkpoints"
        trainer.tblog_dir = context.directory / "tensorboard"
        if run.reporter is not None:
            if run.reporter.trainer is not trainer:
                raise ValueError("Run reporter belongs to a different Trainer")
            run.reporter.tblog_dir = trainer.tblog_dir

        trainer.train(
            run.train_loader,
            run.val_loader,
            run.aux_loaders,
            session_name="train",
            reporter=run.reporter,
            **asdict(run.options),
        )

        # save the returned objective state before workflow eval can alter it
        trainer.save_state(context.directory / "state.pt")
        scores = list(self.evaluate(context, run))
        keys = [(s.scope, s.metric) for s in scores]
        if not scores or len(set(keys)) != len(keys):
            raise ValueError(
                "Evaluation requires unique, nonempty scope/metric scores"
            )

        write_records(
            context.directory / "records.json",
            trainer.record_index,
            self.encode_observation,
        )
        self.artifacts(context, run)
        write_json(
            context.directory / "result.json",
            {
                "schema": 1,
                "spec": context.spec.payload(),
                "scores": [asdict(s) for s in scores],
            },
        )

    def _result(self, spec: RunSpec) -> tuple[Path, dict[str, Any]] | None:
        folder = self.output / "runs" / spec.key
        status_path = folder / "status.json"
        if not status_path.exists():
            return None

        status = read_json(status_path)
        if status["state"] != "complete":
            return None

        directory = folder / status["attempt"]
        for name in ("result.json", "records.json", "state.pt"):
            if not (directory / name).is_file():
                raise FileNotFoundError(
                    f"Incomplete committed run: {directory / name}"
                )

        result = read_json(directory / "result.json")
        if result.get("schema") != 1 or result["spec"] != spec.payload():
            raise ValueError(f"Run configuration differs: {spec.key}")

        return directory, result

    def records(self, spec: RunSpec) -> RecordIndex[Record[O] | ScalarRecord]:
        result = self._result(spec)

        if result is None:
            raise ValueError("Run is not complete")

        return read_records(
            result[0] / "records.json", self.decode_observation
        )

    def analyze(
        self,
        *,
        allow_partial: bool = False,
        methods: Sequence[str] | None = None,
        confidence: float = 0.95,
        resamples: int = 2000,
        random_seed: int = 0,
        publication: Mapping[str, Any] | None = None,
        plots: bool = True,
    ) -> dict[str, Any]:
        """
        Rebuild JSON/CSV/TeX and optional figures without training/loading
        weights.

        All requested runs and consistent score coverage are required by
        default. Partial summaries name missing runs and retain each cell's
        actual seeds. Publication kwargs go to
        utils.tables.write_publication_table.
        """

        manifest = read_json(self.output / "experiment.json")
        if (
            manifest.get("schema") != 1
            or manifest["metadata"] != self.metadata
        ):
            raise ValueError("Experiment metadata differs")

        for spec in self.runs:
            if manifest["runs"].get(spec.key) != spec.payload():
                raise ValueError(
                    f"Run is not registered with this config: {spec.key}"
                )

        available = {r.method for r in self.runs}
        selected = available if methods is None else set(methods)

        if not selected or selected - available:
            raise ValueError("Select known, nonempty methods")

        observations, missing = [], []
        coverage = {}
        for spec in self.runs:
            if spec.method not in selected:
                continue

            result = self._result(spec)
            if result is None:
                missing.append(spec.key)
                continue

            scores = [Score(**s) for s in result[1]["scores"]]
            keys = {(s.scope, s.metric) for s in scores}

            if len(keys) != len(scores) or not keys:
                raise ValueError(f"Invalid scores: {spec.key}")

            if spec.method in coverage and keys != coverage[spec.method]:
                raise ValueError(
                    f"Inconsistent score coverage for {spec.method}"
                )

            coverage[spec.method] = keys
            observations.extend(
                dict(variant=spec.method, seed=spec.seed, **asdict(score))
                for score in scores
            )

        if missing and not allow_partial:
            raise ValueError(
                f"Incomplete runs: {missing}; resume or allow_partial=True"
            )
        if not observations:
            raise ValueError("No completed observations")

        summary = summarize(
            observations,
            confidence=confidence,
            resamples=resamples,
            random_seed=random_seed,
        )
        summary.update(metadata=self.metadata, missing_runs=missing)
        output = self.output / "analysis"
        write_summary(summary, output)

        if publication is not None:
            write_publication_table(summary, output, **dict(publication))

        if plots:
            self.plot_summary(summary, output)
        return summary

    def plot_summary(self, summary: Mapping[str, Any], output: Path) -> None:
        """
        Plot summary override for domain-specific figures.

        The default behavior compares means and confidence intervals.
        """

        plot_run_summary(summary, output / "performance.pdf")
