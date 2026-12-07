"""Constructs for managing experiment sessions and training runs."""

import json
import hashlib
from abc import ABC, abstractmethod
from math import isfinite
from uuid import uuid4
from typing import Any, cast, TypedDict, NotRequired
from pathlib import Path
from contextlib import nullcontext, contextmanager, AbstractContextManager
from collections.abc import Mapping, Iterable, Sequence, Generator

from domainlib.environment import Environment
from domainlib.environments import environment_map

from trainlib.record import RecordIndex, ReportIndex
from trainlib.channel import Channel
from trainlib.utils.config import merge_config
from trainlib.utils.session import preserve_host_rng_state
from trainlib.console.output import RunOutput
from trainlib.utils.artifacts import (
    read_json,
    write_json,
    read_records,
    write_records,
    exclusive_directory,
)
from trainlib.utils.record_reports import (
    read_record_reports,
    write_record_reports,
)

type Scores = Mapping[str, Mapping[str, float]]


class Component(TypedDict):
    """Registered constructor name and JSON-compatible keyword arguments."""

    name: str
    kwargs: NotRequired[dict[str, Any]]


class DataSplit(TypedDict):
    """Optional post-construction dataset split config."""

    fracs: dict[str, float]
    kwargs: NotRequired[dict[str, Any]]


class DataConfig(TypedDict, total=False):
    """Supported data config, including splits or named datasets."""

    dataset: Component | str
    datasets: dict[str, Component | str]
    split: DataSplit
    dataloader: Component


class RunConfig(TypedDict, total=False):
    """Serializable identity of a single independently reportable trial."""

    name: str
    run_group: str
    variant: str
    base_variant: str | None
    seed: int
    factors: dict[str, Any]
    run_type: str
    environment: Component | None
    observations: dict[str, Any]


class Run[C: RunConfig](ABC):
    """A seeded unit of work representing an evaluation process.

    Runs are considered "atomic" in that they should embody an individual
    element of a RunGroup. It's at this level that individual seeds are made
    concrete, so Runs shouldn't attempt to do anything beyond the scope of an
    identifiable trial

    Initialization prepares serializable configuration only. Component and
    dataset creation belongs in execute (or a construction method it calls).
    RunGroup applies the seed before execution; returned records and scores
    are persisted by the group, independently of the execution strategy.
    """

    def __init__(self, config: C) -> None:
        self.config = self.prepare(config)

    def prepare(self, config: C) -> C:
        """Validate spec structure with value checks."""
        merged = merge_config({}, config)
        fields = {"name": "run", "seed": 0, **merged}
        serialized = json.dumps(fields, allow_nan=False)
        values = json.loads(serialized)
        for key in ("name", "run_group", "variant"):
            if key in values and (
                not isinstance(values[key], str) or not values[key]
            ):
                raise ValueError(f"Run {key} must be a non-empty string")

        base_variant = values.get("base_variant")
        if base_variant is not None and (
            not isinstance(base_variant, str) or not base_variant
        ):
            raise ValueError("Run base_variant must be a name or null")

        seed = values["seed"]
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Seed must be an integer in [0, 2**32)")

        environment = values.get("environment")
        if environment is not None:
            message = "Environment requires name and optional kwargs"
            if not isinstance(environment, dict):
                raise ValueError(message)
            if environment.keys() - {"name", "kwargs"}:
                raise ValueError(message)

            name = environment.get("name")
            kwargs = environment.get("kwargs", {})
            if not isinstance(name, str) or not isinstance(kwargs, dict):
                raise ValueError(message)

            environment_map[name]

        if not isinstance(values.get("observations", {}), dict):
            raise ValueError("Observations must be a mapping")

        identity = f"{type(self).__module__}:{type(self).__qualname__}"
        if values.get("run_type", identity) != identity:
            raise ValueError("Run type differs from the configured executor")

        values["run_type"] = identity
        return cast(C, values)

    def channels(self) -> Iterable[type[Channel[Any, Any]]]:
        """Channels required to reload this run's records without execution."""
        return ()

    def seed_backend(self, seed: int) -> None:
        """Optionally seed a backend that uses global random state."""

    @classmethod
    def configure_worker(cls, threads: int) -> None:
        """Optionally configure the backend before building a spawned run."""

    def preserve_backend_rng(self) -> AbstractContextManager[None]:
        """Optionally preserve backend RNGs around data preparation."""
        return nullcontext()

    @contextmanager
    def preserve_rng_state(self) -> Generator[None]:
        """Isolate preparation draws from the run's global RNG streams."""
        with preserve_host_rng_state(), self.preserve_backend_rng():
            yield

    @abstractmethod
    def execute(
        self,
        directory: Path,
        *,
        environment: Environment | None,
        observations: Mapping[str, Any],
        progress: bool,
        console: bool,
        output: RunOutput,
    ) -> tuple[RecordIndex, Scores]:
        """Construct and execute the trial, returning records and final scores.

        This is the primary entry point for downstream specialization of run
        execution. The base class here is fully independent of any concrete
        execution machinery, leaving it entirely to paradigm-specific setups,
        including settings that don't strictly need to use ``trainlib``
        constructs for training or evaluation.

        For example, a plugin package may want to hook into the ``Experiment``
        ecosystem to manage automatically seeded run variations and perform
        default analyses/tabulation, but bring its own pre-trained model and
        evaluation strategy. While it may be pertinent to wrap such a model as
        an ``Estimator``, it's not strictly required, and clearly such a case
        would not require a ``Trainer.train()`` call to facilitate
        optimization. So we don't presuppose any structure here given the
        ``Run's`` general positioning, but an otherwise canonical, concrete
        in-package definition is provided with the ``runs.train.TrainRun``
        subclass.
        """
        ...


class RunStore[R: RunConfig]:
    """Centralized manager for run manifests, checkpoints, and saved results.

    Run stores are built around a central path, where all experiment and run
    metadata are written. This class provides canonical readers and writers for
    the various components of the experiment data/file structures.

    Operational details:

    - Attempted runs are treated as immutable. Once a named run is attempted in
      an experiment, at least through this writer API, we disallow any updates
      to it.
    - Existing experiments can be extended, however: resumed experiments can
      add named runs when appropriate ``resume`` flags are set.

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
        """Get experiment manifest.

        Manifests principally include metadata (provided directly to instances
        of this class) and a collection of named run configurations that've
        been registered.
        """
        saved = read_json(self.output / "experiment.json")

        if saved.get("schema") != 3:
            raise ValueError("Experiment format differs")
        if saved["metadata"] != self.metadata:
            raise ValueError("Experiment metadata differs")

        return saved

    def spec(self, name: str) -> R:
        """Get the spec for a recorded run.

        The manifest stores run config as a collection of key-indexed run
        objects. For instance:

        .. code-block:: text

            "runs": {
              "14eddc17e6d6dc9d": {
                "name": "mlp-small-1",
                "seed": 1,
                "estimator": {"name": "mlp", "kwargs": {}},
                "max_epochs": 40,
                ...
              },
              ...
            }

        This method returns the single corresponding object for the provided
        name.
        """
        return self.manifest["runs"][self.run_key({"name": name})]

    def run_directory(self, spec: R) -> Path:
        """Get the path where the provided spec will store artifacts.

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
            │   ├── progress.json
            │   ├── runtime.json
            │   │
            │   ├── state.* (optional backend checkpoint)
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

    def status(self, spec: R) -> tuple[str, str] | None:
        """Read the status data for the provided run spec.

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

    def attempt_directory(
        self, spec: R, *, validate: bool = True
    ) -> Path | None:
        """Get the path to the completed attempt for the provided run spec.

        Note that this method filters out unsuccessful attempts, returning
        ``None`` if there's not a completed attempt in the run directory. If
        one is present, key artifacts and the consistency of their contents is
        checked, throwing errors on failure (thanks to the ``check()`` call).
        Set ``validate=False`` if the caller will check the attempt directly.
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
        if validate:
            self.check(attempt_dir, spec)

        return attempt_dir

    def check(self, attempt_dir: Path, spec: R) -> dict[str, Any]:
        """Check consistency of artifacts in an attempt with the provided spec.

        This method throws an error if there are missing items or
        inconsistencies. Note that this does *not* require the attempt be
        completed; barring an outer run status, this is effectively a
        prerequisite check for determining completeness. The read result JSON
        content is returned if checks pass.
        """
        artifacts = (
            "config.json",
            "result.json",
            "records.json",
            "progress.json",
        )
        for artifact in artifacts:
            if not (attempt_dir / artifact).is_file():
                raise FileNotFoundError(
                    f"Missing run artifact: {attempt_dir / artifact}"
                )

        config = read_json(attempt_dir / "config.json")
        result = read_json(attempt_dir / "result.json")

        spec_data = self._spec_data(spec)
        spec_valid = result["spec"] == spec_data
        scheme_valid = result.get("schema") == 3
        config_valid = config == spec_data

        if not (spec_valid and scheme_valid and config_valid):
            raise ValueError("Run configuration invalid")

        return result

    def verify(self, specs: Iterable[R]) -> dict[str, R]:
        """Check provided run specs and return the stored manifest's runs.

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
        return saved

    @contextmanager
    def session(
        self,
        specs: list[R],
        *,
        resume: bool = False,
    ) -> Generator[None, None, None]:
        """Open a session context for interacting with an experiment directory.

        This context locks external writes to the output directory while open.
        A few sanity checks must pass before the context is granted, namely
        disk consistency with the runs in the current instance's manifest and
        proper use of ``resume``.
        """
        runs = {self.run_key(s): self._spec_data(s) for s in specs}
        if not runs or len(runs) != len(specs):
            raise ValueError("Provide uniquely named runs")

        expected = {"schema": 3, "metadata": self.metadata, "runs": runs}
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
    def attempt(self, spec: R) -> Generator[Path, None, None]:
        """Record attempt status and commit after checking outputs exist."""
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

    def select(
        self,
        *,
        variants: Sequence[str] | None = None,
        run_groups: Sequence[str] | None = None,
        seeds: Sequence[int] | None = None,
        verify: Iterable[R] = (),
    ) -> list[R]:
        """Select registered runs by variant, execution group, and seed.

        This just grabs all run specs found in the manifest and filters by the
        provided groups and/or seeds. Any specs supplied for verification are
        checked against the same manifest before filtering.
        """
        specs = list(self.verify(verify).values())
        available = {spec.get("variant", spec["name"]) for spec in specs}
        selected = available if variants is None else set(variants)

        if not selected or selected - available:
            raise ValueError("Select known, nonempty variants")

        if run_groups is not None and (
            not run_groups
            or set(run_groups) - {spec.get("run_group") for spec in specs}
        ):
            raise ValueError("Select known, nonempty execution groups")

        result = [
            spec
            for spec in specs
            if spec.get("variant", spec["name"]) in selected
            and (run_groups is None or spec.get("run_group") in run_groups)
            and (seeds is None or spec["seed"] in seeds)
        ]

        if not result:
            raise ValueError("No runs match the selected groups and seeds")

        return result

    def records(
        self,
        spec: R,
        channels: Iterable[type[Channel[Any, Any]]],
    ) -> RecordIndex:
        """Read and interpret written records using the provided channels.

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

    def result(self, spec: R) -> Scores | None:
        """Read and sanitize results (scores) from a completed run spec."""
        attempt_dir = self.attempt_directory(spec, validate=False)
        if attempt_dir is None:
            return None

        result = self.check(attempt_dir, spec)
        return self.scores(result["scores"])

    def report_records(
        self,
        spec: R,
        channels: Iterable[type[Channel[Any, Any]]],
        *,
        refresh: bool = False,
        include_final: bool = True,
    ) -> ReportIndex:
        """Read metric history and final records needed for basic reports."""
        attempt_dir = self.attempt_directory(spec)
        if attempt_dir is None:
            raise ValueError("Run is not complete")

        return read_record_reports(
            attempt_dir / "records.json",
            channels,
            refresh=refresh,
            include_final=include_final,
        )

    def save(
        self,
        attempt_dir: Path,
        records: RecordIndex,
        scores: Scores,
    ) -> None:
        """Write channel records and final scores for the provided attempt."""
        scores = self.scores(scores)
        config = read_json(attempt_dir / "config.json")

        write_records(attempt_dir / "records.json", records)
        write_record_reports(attempt_dir / "records.json", records)
        write_json(
            attempt_dir / "result.json",
            {
                "schema": 3,
                "spec": config,
                "scores": scores,
            },
        )

    @staticmethod
    def scores(scores: Scores) -> Scores:
        """Sanitize scores.

        Under ideal conditions, this method does nothing; scores should be
        written with appropriate labels and finite, floating point values. It
        otherwise serves as a simple conversion/sanitation function, and will
        throw errors if there are unreconcilable issues with the provided
        scores mapping.

        Note that ``Scores`` are shaped like

        {
            "group": {
                "metric-1": 1.0,
                ...,
                "metric-N": 1.0,
            },
            ...
        }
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
    def _spec_data(spec: RunConfig) -> dict[str, Any]:
        """Normalize a run spec to its representation as a JSON artifact."""
        return json.loads(json.dumps(spec, allow_nan=False))

    @staticmethod
    def run_key(spec: RunConfig) -> str:
        """Stable directory key for a run's name."""
        name = spec.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Run name must be non-empty")

        return hashlib.sha256(name.encode()).hexdigest()[:16]
