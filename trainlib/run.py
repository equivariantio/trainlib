"""
Constructs for managing experiment sessions and training runs
"""

import json
import hashlib
from math import isfinite
from uuid import uuid4
from typing import Any
from pathlib import Path
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from collections.abc import Mapping, Iterable, Generator

from torch.utils.tensorboard import SummaryWriter

from trainlib.loss import Loss
from trainlib.record import RecordIndex, RecordChannel
from trainlib.measure import Measure
from trainlib.reporter import Reporter
from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveData
from trainlib.optimizer import Optimizer
from trainlib.dataloader import DataLoader
from trainlib.utils.artifacts import (
    read_json,
    write_json,
    read_records,
    write_records,
    exclusive_directory,
)

type Scores = Mapping[str, Mapping[str, float]]

@dataclass
class RunSpec:
    """
    Specification for a run to be recorded on disk.
    """

    method: str
    seed: int
    config: dict[str, Any] | None = None
    train_kwargs: dict[str, Any] | None = None

@dataclass(kw_only=True)
class Run[D: ObjectiveData, O]:
    """
    Builder output for constructing a Trainer and calling its train method.

    Components and loaders are retained by reference. The runner owns Trainer
    construction, execution and reporting. Optional evaluation loaders specify
    named datasets for the experiment's final evaluation; otherwise it uses
    the training, validation and auxiliary loaders.
    """

    # required args of Trainer(...)
    estimator: Estimator[D]
    optimizer: Optimizer[D]
    loss: Loss[D]

    # required args of Trainer.train(...)
    train_loader: DataLoader[Any, D]

    # optional args of the Trainer(...)
    val_loss: Loss[D] | None = None
    measure: Measure[D, O] | None = None
    reporter: Reporter[D, O] | None = None
    device: str | None = None
    chkpt_dir: str | Path = "chkpt/"
    tblog_dir: str | Path = "tblog/"
    trace_graph: bool = False

    # optional args of Trainer.train(...)
    val_loader: DataLoader[Any, D] | None = None
    aux_loaders: list[DataLoader[Any, D]] | None = None
    max_epochs: int = 10
    stop_after_epochs: int = 5
    summarize_every: int = 1
    chkpt_every: int = 1
    session_name: str | None = None
    summary_writer: SummaryWriter | None = None
    restore_best: bool = True

    evaluation_loaders: Mapping[str, DataLoader[Any, D]] | None = None


class RunStore:
    """
    Centralized manager for run manifests, checkpoints, and saved results.

    Run stores are built around a central path, where all experiment and run
    metadata are written. This class provides canonical readers and writers for
    the various components of the experiment data/file structures.

    Operational details:

    - Attempted runs are treated as immutable. Once a particular run
      (method+seed) is attempted in an experiment, at least through this
      writer API, we disallow any updates to it.
    - Existing experiments can be extended, however: resumed experiments can
      add new methods or seeds when appropriate ``resume`` flags are set.

    Across this class, methods are broadly scoped to either a "session" or a
    "run attempt." Sessions refer to a collection of related runs (commonly
    organized by an ``Experiment``), while attempts refer to the (possibly
    many) individual processes that produce a single run. A "run" is
    effectively taken to mean a "successful attempt of the run's spec," but you
    might formally think of a run as a container for an arbitrary number of
    attempts (with 1 success, N failures; we keep failed attempts on disk). So:
    attempts comprise runs, runs comprise sessions.

    Note that many methods "deal in attempts" only in the sense that they must
    filter attempts in a run directory, but otherwise only return something of
    substance when there is a successfully completed attempt at the run.
    """

    def __init__(
        self,
        output: str | Path,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.output = Path(output).resolve()
        self.metadata = json.loads(
            json.dumps(dict(metadata or {}), allow_nan=False)
        )

    @property
    def manifest(self) -> dict[str, Any]:
        """
        Get experiment manifest.

        Manifests principally include metadata (provided directly to instances
        of this class) and a collection of run specs, which details methods and
        seeds that've been evaluated.
        """

        saved = read_json(self.output / "experiment.json")

        if saved.get("schema") != 2:
            raise ValueError("Experiment format differs")
        if saved["metadata"] != self.metadata:
            raise ValueError("Experiment metadata differs")

        return saved

    def spec(self, method: str, seed: int) -> RunSpec:
        """
        Get the spec for a recorded run.

        The manifest stores run config as a collection of key-indexed run
        objects. For instance:

        .. code-block:: text

            "runs": {
              "14eddc17e6d6dc9d-seed-1": {
                "method": "mlp",
                "seed": 1,
                "config": {
                  "widths": [
                    8
                  ],
                  "epochs": 40
                }
              },
              ...
            }

        This method returns the single corresponding object for the provided
        method and seed.
        """

        spec_base = RunSpec(method=method, seed=seed)
        spec = self.manifest["runs"][self.run_key(spec_base)]
        return RunSpec(**spec)

    def run_directory(self, spec: RunSpec) -> Path:
        """
        Get the path where the provided spec will store artifacts.

        Note that run directories are organized with a top-level status file
        and a collection of attempt directories:

        .. code-block:: text

            <run-key>/
            ├── status.json
            ├── attempt-<uuid4>/
            │   ├── checkpoints/
            │   ├── tensorboard/
            │   ├── config.json
            │   ├── result.json
            │   ├── records.json
            │   ├── training.json
            │   │
            │   ├── state.pt
            │   │
            │   └── history.csv
            │   ...
            └── attempt-<uuid4>/

        This method returns the path to the ``<run-key>/`` parent, resolved in
        the context of the experiment path, i.e.,

        <experiment-name> / runs / <run-key>

        """

        run_key = self.run_key(spec)
        run_dir = self.output / "runs" / run_key
        return run_dir

    def status(self, spec: RunSpec) -> tuple[str, str] | None:
        """
        Read the status data for the provided run spec.

        This method reads the spec's ``status.json`` file, which includes up to
        three fields:

        1. ``state``: the state of the most recent run attempt, one of:

            - "running": current attempt is actively running
            - "interrupted": last attempt was interrupted
            - "failed": last attempt explicitly failed due to error
            - "complete": run successfully completed

        2. ``attempt``: name of the most recent run attempt, i.e., the attempt
            ID to which that ``state`` attribute applies

        3. (optional) ``error``: description of the recorded error if the
            latest attempt failed

        Note that if a run has ever successfully completed, that attempt will
        always considered the most recent (run artifacts are immutable once a
        complete attempt is recorded).
        """

        run_dir = self.run_directory(spec)
        status_file = run_dir / "status.json"

        if not status_file.exists():
            return None

        status_data = read_json(status_file)
        return status_data["state"], status_data["attempt"]

    def attempt_directory(self, spec: RunSpec) -> Path | None:
        """
        Get the path to the completed attempt for the provided run spec.

        Note that this method filters out unsuccessful attempts, returning
        ``None`` if there's not a completed attempt in the run directory. If
        one is present, key artifacts and the consistency of their contents is
        checked, throwing errors on failure (thanks to the ``check()`` call).
        """

        # check the run has a recorded status (or exists at all)
        status = self.status(spec)
        if status is None:
            return None

        # and if a status exists, that the run has completed
        state, attempt = status
        if state != "complete":
            return None

        run_dir = self.run_directory(spec)
        attempt_dir = run_dir / attempt

        # verify all key artifacts are present and consistent in the attempt
        self.check(attempt_dir, spec)

        return attempt_dir

    def check(self, attempt_dir: Path, spec: RunSpec) -> None:
        """
        Check consistency of artifacts in an attempt with the provided spec.

        This method returns nothing, just throws an error if there are issues
        if there are missing items or inconsistencies. Note that this does
        *not* require the attempt be completed; barring an outer run status,
        this is effectively a prerequisite check for determining completeness.
        """

        artifacts = ("config.json", "result.json", "records.json", "state.pt")
        for artifact in artifacts:
            if not (attempt_dir / artifact).is_file():
                raise FileNotFoundError(
                    f"Missing run artifact: {attempt_dir / artifact}"
                )

        config = read_json(attempt_dir / "config.json")
        result = read_json(attempt_dir / "result.json")

        spec_data = self._spec_data(spec)
        spec_valid = result["spec"] == spec_data
        scheme_valid = result.get("schema") == 2
        config_valid = config == spec_data

        if not (spec_valid and scheme_valid and config_valid):
            raise ValueError("Run configuration invalid")

    def verify(self, specs: Iterable[RunSpec]) -> None:
        """
        Check provided run specs against the stored manifest.

        This just ensures each of the provided runs in ``specs`` are actually
        present in the recorded run spec at the store's path (there needs to be
        a run on disk for each run in ``specs``, but not necessarily the other
        way around). Note that this doesn't imply each run spec was completed
        successfully, just that it was *attempted* (since that's enough for the
        indexed directory to be created when using ``RunStore.attempt``).
        """

        saved = self.manifest["runs"]
        for spec in specs:
            run_key = self.run_key(spec)
            if saved.get(run_key) != self._spec_data(spec):
                raise ValueError(
                    f"Run is not registered with this configuration: {run_key}"
                )

    @contextmanager
    def session(
        self,
        specs: list[RunSpec],
        *,
        resume: bool = False,
    ) -> Generator[None, None, None]:
        """
        Open a session context for interacting with an experiment directory.

        This context locks external writes to the output directory while open.
        A few sanity checks must pass before the context is granted, namely
        disk consistency with the runs in the current instance's manifest and
        proper use of ``resume``.
        """

        runs = {self.run_key(s): self._spec_data(s) for s in specs}
        if not runs or len(runs) != len(specs):
            raise ValueError("Provide unique method/seed runs")

        expected = {"schema": 2, "metadata": self.metadata, "runs": runs}
        with exclusive_directory(self.output):
            exp_path = self.output / "experiment.json"
            output_files = self.output.iterdir()

            if exp_path.exists():
                if not resume:
                    raise FileExistsError("Experiment exists; use resume=True")

                for key, spec in self.manifest["runs"].items():
                    if runs.get(key) != spec:
                        raise ValueError(
                            "Resume must retain all existing runs unchanged"
                        )
            elif any(p.name != ".experiment.lock" for p in output_files):
                raise FileExistsError(
                    "A new experiment requires an empty directory"
                )

            write_json(exp_path, expected)
            yield

    @contextmanager
    def attempt(self, spec: RunSpec) -> Generator[Path, None, None]:
        """
        Record attempt status and commit after required outputs exist.
        """

        # verify spec in manifest and is not yet complete
        self.verify([spec])
        if self.result(spec) is not None:
            raise FileExistsError("Completed runs cannot be overwritten")

        # create new attempt directory and write config
        run_dir = self.run_directory(spec)
        attempt_dir = run_dir / f"attempt-{uuid4().hex}"

        attempt_dir.mkdir(parents=True)
        write_json(attempt_dir / "config.json", self._spec_data(spec))

        # set "running" status and record new attempt name at the run level
        status = {"state": "running", "attempt": attempt_dir.name}
        write_json(run_dir / "status.json", status)

        try:
            yield attempt_dir

            # after context closure, check materials in the attempt dir
            self.check(attempt_dir, spec)
        except BaseException as error:
            state = "interrupted"
            if isinstance(error, Exception):
                state = "failed"

            status.update(
                state=state,
                error=f"{type(error).__name__}: {error}",
            )

            write_json(run_dir / "status.json", status)
            raise
        else:
            status["state"] = "complete"
            write_json(run_dir / "status.json", status)

    def records(
        self,
        spec: RunSpec,
        channels: Iterable[RecordChannel[Any, Any]],
    ) -> RecordIndex:
        """
        Read and interpret written records using the provided channels.

        This method defers logic to the ``read_records`` utility, which
        requires that the ``channels`` cover all of the named channels amongst
        the records on disk. That is, for each channel label used in the
        records JSON, there must be a correspondingly named channel in the
        supplied ``channels``. This doesn't guarantee that
        decoding/interpretation will come from the same channels that were
        responsible for the original encoding; that level of consistency is up
        to the caller.
        """

        attempt_dir = self.attempt_directory(spec)
        if attempt_dir is None:
            raise ValueError("Run is not complete")

        return read_records(attempt_dir / "records.json", channels)

    def result(self, spec: RunSpec) -> Scores | None:
        """
        Read and sanitize results (scores) from a completed run spec.
        """

        attempt_dir = self.attempt_directory(spec)
        if attempt_dir is None:
            return None

        result = read_json(attempt_dir / "result.json")
        return self.scores(result["scores"])

    def save(
        self,
        attempt_dir: Path,
        records: RecordIndex,
        scores: Scores,
    ) -> None:
        """
        Write channel records and final scores for the provided attempt.
        """

        scores = self.scores(scores)
        config = read_json(attempt_dir / "config.json")

        write_records(attempt_dir / "records.json", records)
        write_json(
            attempt_dir / "result.json",
            {
                "schema": 2,
                "spec": config,
                "scores": scores,
            },
        )

    @staticmethod
    def scores(scores: Scores) -> Scores:
        """
        Sanitize scores.

        Under ideal conditions, this method does nothing; scores should be
        written with appropriate labels and finite, floating point values. It
        otherwise serves as a simple conversion/sanitation function, and will
        throw errors if there are unreconcilable issues with the provided
        scores mapping.
        """
        result = {}
        for group, metrics in scores.items():
            if not isinstance(group, str) or not group or not metrics:
                raise ValueError("Scores require named, non-empty groups")

            result[group] = {}
            for name, value in metrics.items():
                value = float(value)
                if not (isinstance(name, str) and name and isfinite(value)):
                    raise ValueError("Scores require named, finite metrics")
                result[group][name] = value

        if not result:
            raise ValueError("Evaluation must produce scores")

        return result

    @staticmethod
    def _spec_data(spec: RunSpec) -> dict[str, Any]:
        """
        Normalize a run spec to its representation as a JSON artifact.
        """

        return json.loads(json.dumps(asdict(spec), allow_nan=False))

    @staticmethod
    def run_key(spec: RunSpec) -> str:
        """
        Stable directory key for a run's method and seed.
        """

        if not spec.method:
            raise ValueError("Method name must be non-empty")
        if not (0 <= spec.seed < 2**32):
            raise ValueError("Seed must be in [0, 2**32)")

        digest = hashlib.sha256(spec.method.encode()).hexdigest()[:16]
        return f"{digest}-seed-{spec.seed}"
