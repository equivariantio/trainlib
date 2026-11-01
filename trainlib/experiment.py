"""Lightweight orchestration of independent model evaluation/update runs."""

import json
from abc import ABC, abstractmethod
from typing import Any, cast, TypedDict
from pathlib import Path
from collections.abc import Mapping, Callable, Iterable, Sequence

from trainlib.run import Run, RunStore
from trainlib.record import RecordIndex
from trainlib.channel import Channel
from trainlib.plotter import Plotter, RecordFigure
from trainlib.tabulator import Tabulator
from trainlib.utils.plot import use_style, save_figure
from trainlib.utils.config import merge_config
from trainlib.utils.console import ConsoleDisplay
from trainlib.utils.session import seed_all_backends
from trainlib.utils.artifacts import read_json, write_json
from trainlib.utils.statistics import (
    summarize,
    paired_differences,
    score_observations,
)


class AnalysisKwargs(TypedDict, total=False):
    """Selections and output options for analyzing saved experiment scores."""

    run_groups: Sequence[str] | None
    seeds: Sequence[int] | None
    groups: Sequence[str] | None
    metrics: Sequence[str] | None
    allow_partial: bool
    confidence: float
    resamples: int
    random_seed: int
    publication: Mapping[str, Any] | None
    plots: bool
    regenerate_runs: bool


class Experiment[R: Run](ABC):
    """Execution manager for model evaluation/update experiments.

    Experiments are generic in their supported run configuration through the
    type bound ``R``. In effect, an ``Experiment`` fixes the objective and
    shape of measurements to record (through the expected ``Run`` structure),
    then iterates over the run variations (model/seed/etc settings), indexing
    those measurements for each model/eval setup.

    Final run configs are constructed from both a specified ``common`` base and
    the variants in ``runs``, after which an optional ``build`` function is
    invoked for each (to handle any ad hoc structural adjustments one may want
    to supply at runtime).

    Other involved constructs:

    - ``RunStore`` objects facilitate consistent access and storage (reads and
      writes to disk) of experiment metadata, run checkpoints, etc.
    - ``Tabulator`` and ``Plotter`` prepare record-based outputs.

    Execution supplies final scores; Experiment summarizes saved records.

    The Experiment directory structure is shaped as follows:

    .. code-block:: text

        <experiment>/
            analysis/
            runs/
            ├── <run-key-1>/
            │   ├── status.json
            │   ├── attempt-<uuid4>/
            │   │   ├── checkpoints/
            │   │   ├── tensorboard/
            │   │   ├── config.json
            │   │   ├── result.json
            │   │   ├── records.json
            │   │   ├── runtime.json
            │   │   │
            │   │   ├── state.pt (optional)
            │   │   │
            │   │   └── history.csv
            │   │   ...
            │   └── attempt-<uuid4>/
            │   ...
            └── <run-key-N>/

    """

    def __init__(
        self,
        output: str | Path,
        runs: Mapping[str, R],
        *,
        common: R | None = None,
        build: Callable[[R], R] | None = None,
        figures: Mapping[str, RecordFigure] | None = None,
        comparisons: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        channels: Iterable[type[Channel[Any, Any]]] = (),
        plotter: type[Plotter] = Plotter,
        tabulator: type[Tabulator] = Tabulator,
        plotter_kwargs: Mapping[str, Any] | None = None,
        tabulator_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not runs:
            raise ValueError("Provide named runs")

        self.runs: dict[str, R] = {}
        for name, partial in runs.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Run names must be non-empty strings")

            fields = cast(R, merge_config(common or {}, partial))
            if not isinstance(fields, dict):
                raise ValueError("Run must resolve to a mapping")

            fields["name"] = name
            completed = fields if build is None else build(fields)
            completed = merge_config({}, completed)
            if not isinstance(completed, dict):
                raise ValueError("Built run must resolve to a mapping")

            # run names are managed by the experiment
            self.runs[name] = self.prepare(
                cast(R, {**completed, "name": name})
            )

        for cls, base in ((plotter, Plotter), (tabulator, Tabulator)):
            if not isinstance(cls, type) or not issubclass(cls, base):
                raise TypeError(f"Provide a {base.__name__} subclass")

        self.plotter = plotter
        self.tabulator = tabulator
        self.plotter_kwargs = dict(plotter_kwargs or {})
        self.tabulator_kwargs = dict(tabulator_kwargs or {})
        for kwargs in (self.plotter_kwargs, self.tabulator_kwargs):
            if "record_index" in kwargs:
                raise ValueError("Experiment supplies record_index")
        if {
            "trainer",
            "dataloaders",
            "kw_to_actual",
            "prediction_data",
        } & self.plotter_kwargs.keys():
            raise ValueError("Experiment plotters operate on saved records")

        self.figures = dict(figures or {})
        self.comparisons = dict(comparisons or {})
        self.runstore = RunStore[R](output, metadata=metadata)

        definitions = RecordIndex(channels=channels)
        for run in self.runs.values():
            definitions.register(*self.run_channels(run))
        self.channels = definitions.channels

    def prepare(self, spec: R) -> R:
        """Validate spec structure with a few value checks."""
        values = json.loads(
            json.dumps({"seed": 0, **merge_config({}, spec)}, allow_nan=False)
        )
        for key in ("name", "group"):
            if key in values and (
                not isinstance(values[key], str) or not values[key]
            ):
                raise ValueError(f"Run {key} must be a non-empty string")

        seed = values["seed"]
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Seed must be an integer in [0, 2**32)")

        return cast(R, values)

    def run_channels(self, spec: R) -> Iterable[type[Channel[Any, Any]]]:
        """Channels required to reload this run's records without execution."""
        return ()

    def run(
        self,
        *,
        resume: bool = False,
        continue_on_error: bool = False,
        analyze: bool = True,
        progress: bool = True,
        console: bool = True,
        display: str = "auto",
        width: int | None = None,
        preview: int = 7,
    ) -> dict[str, Any]:
        """Iterate over the named run configs and perform training/evaluation.

        A ``RunStore.session`` facilitates safe, consistent interaction with
        experiment directories (e.g., with write locks, erroring if the
        directory exists but ``resume=False``, etc).

        Note that runs can fail, but directories holding any partial status
        will be retained. By default, a failed run will kill the session, but
        ``continue_on_error=True`` will attempt to continue to the next run
        upon failure. Reports will also handle partial results, aggregating
        details only using successfully completed runs.

        Note: when resuming, all config combinations are iterated over as if
        starting from scratch, with completed runs being skipped. This means we
        don't pick up at some paused "cursor" location where a previous run
        left off and only continue forward, but ``resume=True`` will retry
        previously failed configurations.
        """
        specs = list(self.runs.values())
        completed, failures = [], {}

        with (
            self.runstore.session(specs, resume=resume),
            ConsoleDisplay(
                mode=display,
                width=width,
                enabled=progress or console,
                preview=preview,
            ) as output,
        ):
            output.set_runs(specs)
            output.show_progress = progress
            output.show_metrics = console
            for spec in specs:
                run_key = self.runstore.run_key(spec)

                # skip the run config if it's already been completed
                if self.runstore.result(spec) is not None:
                    completed.append(run_key)
                    output.completed_scores(
                        spec["name"], self.runstore.result(spec) or {}
                    )
                    directory = self.runstore.attempt_directory(spec)

                    # run result available so attempt directory must exist
                    assert directory is not None

                    metadata_path = directory / "progress.json"
                    if metadata_path.exists():
                        metadata = read_json(metadata_path)
                    else:
                        records_json = read_json(directory / "records.json")
                        records = records_json["records"]
                        epochs = [
                            r["epoch"]
                            for r in records
                            if r["session"] != "final"
                        ]
                        metadata = {"epochs": max(epochs, default=0)}

                    output.restore_run(
                        spec["name"],
                        metadata["epochs"],
                        metadata.get("seconds"),
                    )
                    continue

                output.status(spec["name"], "running")
                try:
                    with self.runstore.attempt(spec) as directory:
                        seed_all_backends(spec["seed"])
                        self._execute(
                            spec,
                            directory,
                            progress=progress,
                            console=console,
                            output=output,
                        )

                        # read records back in after run execution
                        records_json = read_json(directory / "records.json")
                        records = records_json["records"]
                        epoch_list = [
                            r["epoch"]
                            for r in records
                            if r["session"] != "final"
                        ]
                        epochs = max(epoch_list, default=0)

                        write_json(
                            directory / "progress.json",
                            {
                                "epochs": epochs,
                                "seconds": output.run_seconds(spec["name"]),
                            },
                        )
                except Exception as error:
                    failures[run_key] = str(error)
                    output.status(spec["name"], "failed")

                    if console:
                        err_str = f"{spec['name']}: {error}"
                        output.message(err_str)

                    if not continue_on_error:
                        raise
                else:
                    completed.append(run_key)

                    output.completed_scores(
                        spec["name"], self.runstore.result(spec) or {}
                    )
                    output.status(spec["name"], "done")

            result = {"completed": completed, "failures": failures}

        if (
            analyze
            and completed
            and any(self.runstore.result(spec) for spec in self.runs.values())
        ):
            result["summary"] = self.analyze(
                allow_partial=bool(failures),
                regenerate_runs=False,
            )

        return result

    @abstractmethod
    def _execute(
        self,
        spec: R,
        directory: Path,
        *,
        progress: bool,
        console: bool,
        output: ConsoleDisplay,
    ) -> None:
        """Execute an attempt and save its records/scores in the run store.

        This is the primary entry point for downstream specialization of run
        execution. The Experiment base class here is fully independent of any
        concrete execution machinery, leaving it entirely to paradigm-specific
        setups, including settings that don't strictly need to use ``trainlib``
        constructs for training or evaluation.

        For example, a plugin package may want to hook into the ``Experiment``
        ecosystem to manage automatically seeded run variations and perform
        default analyses/tabulation, but bring its own pre-trained model and
        evaluation strategy. While it may be pertinent to wrap such a model as
        an ``Estimator``, it's not strictly required, and clearly such a case
        would not require a ``Trainer.train()`` call to facilitate
        optimization. So we don't presuppose any structure here given the
        ``Experiment's`` general positioning, but an otherwise canonical,
        concrete in-package definition is provided with the ``TrainExperiment``
        subclass.

        Note that the run seed is applied before this method is invoked in
        ``run()``, and any thrown exceptions will be caught, written to disk as
        a failure in the run's status file, and re-raised.
        """
        ...

    def records(self, name: str) -> RecordIndex:
        """Passthrough record accessor for the provided run name."""
        return self.runstore.records(
            self.runstore.spec(name),
            channels=self.channels,
        )

    def write_run(
        self, records: RecordIndex, output: Path, *, plots: bool = True
    ) -> None:
        """Write standard run artifacts and optional custom figures.

        In short, this method stores all epoch-wise training records as a
        history trace of the main session, and the final eval session (single
        epoch evaluation on marked dataloaders post validation-based model
        selection) is represented across several formats, including a final TeX
        summary table.
        """
        self.tabulator(
            record_index=records, **self.tabulator_kwargs
        ).write_run(output)

        if not plots:
            return

        self.plotter(record_index=records, **self.plotter_kwargs).write_run(
            output
        )

        # create and save any custom figures
        with use_style():
            for name, figure in self.figures.items():
                save_figure(figure(records), output / f"{name}.pdf")

    def analyze(
        self,
        *,
        run_groups: Sequence[str] | None = None,
        seeds: Sequence[int] | None = None,
        groups: Sequence[str] | None = None,
        metrics: Sequence[str] | None = None,
        allow_partial: bool = False,
        confidence: float = 0.95,
        resamples: int = 2000,
        random_seed: int = 0,
        publication: Mapping[str, Any] | None = None,
        plots: bool = True,
        regenerate_runs: bool = True,
    ) -> dict[str, Any]:
        """Summarize completed runs.

        If there are incomplete runs in the experiment and ``allow_partial`` is
        not enabled, this will error, requiring either 1) you set that flag,
        understanding the reported scores may be improper and unfair across
        compared settings, or 2) you simply resume the experiment, which should
        pick up and re-run all yet-to-run or failed settings automatically.

        On resampling:

        """
        self.runstore.verify(self.runs.values())

        specs = self.runstore.select(groups=run_groups, seeds=seeds)
        completed, results, missing = [], [], []
        for spec in specs:
            scores = self.runstore.result(spec)
            if scores is None:
                missing.append(self.runstore.run_key(spec))
            else:
                completed.append(spec)
                results.append(
                    (spec.get("group", spec["name"]), spec["seed"], scores)
                )

        if missing and not allow_partial:
            raise ValueError(
                f"Incomplete runs: {missing}; resume or allow_partial=True"
            )

        observations = score_observations(
            results, groups=groups, metrics=metrics
        )
        if not observations:
            raise ValueError("No completed observations")

        summary = summarize(
            observations,
            confidence=confidence,
            resamples=resamples,
            random_seed=random_seed,
        )
        summary.update(metadata=self.runstore.metadata, missing_runs=missing)
        output = self.runstore.output / "analysis"

        report = self.tabulator(
            record_index=RecordIndex(channels=self.channels),
            **self.tabulator_kwargs,
        )
        report.write_summary(summary, output)

        if publication is not None:
            report.write_publication(summary, output, **dict(publication))

        selected = {row["variant"] for row in observations}
        references = {
            group: reference
            for group, reference in self.comparisons.items()
            if group in selected and reference in selected
        }

        if references:
            deltas = paired_differences(summary, references)
            report.write_summary(deltas, output / "paired-differences")

            if publication is not None:
                report.write_publication(
                    deltas,
                    output / "paired-differences",
                    **{**dict(publication), "rank": False},
                )

        if regenerate_runs:
            for spec in completed:
                self.write_run(
                    self.runstore.records(spec, channels=self.channels),
                    self.runstore.attempt_directory(spec),
                    plots=plots,
                )

        if plots:
            self.plotter(
                record_index=RecordIndex(channels=self.channels),
                **self.plotter_kwargs,
            ).write_summary(summary, output)

        return summary
