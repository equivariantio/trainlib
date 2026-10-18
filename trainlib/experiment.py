"""
Lightweight orchestration of independent Trainer runs
"""

from copy import deepcopy
from typing import Any, TypedDict
from pathlib import Path
from collections.abc import Mapping, Callable, Iterable, Sequence

from tqdm import tqdm

from trainlib.run import Run, RunStore
from trainlib.record import RecordIndex, RecordProcessor
from trainlib.channel import Channel
from trainlib.plotter import Plotter, RecordFigure
from trainlib.trainer import Trainer
from trainlib.channels import channel_map, LossChannel, DurationChannel
from trainlib.objective import ObjectiveData
from trainlib.tabulator import Tabulator
from trainlib.utils.plot import use_style, save_figure, plot_run_summary
from trainlib.construction import prepare_run, construct_run
from trainlib.utils.tables import write_summary, write_publication_table
from trainlib.utils.artifacts import write_json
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


class Experiment[D: ObjectiveData, O]:
    """
    Execution manager for model training experiments.

    Experiments are generic in the structure of objective data (``D``) and a
    measurement type (``O``), and executed Trainers share these type variables.
    Each ``Run`` configuration corresponds to a particular estimator config,
    objective components, data loaders and training parameters. Experiment
    constructs a Trainer and Reporter for each attempt using those components
    and its managed execution settings.

    An optional ``build`` function completes each named ``Run`` after common
    fields are merged. It returns configuration descriptions before any live
    components are constructed. In effect, an ``Experiment`` fixes the
    objective and shape of measurements to record, then iterates over the
    provided model/seed/etc settings, indexing those measurements for each
    model/eval setup. Builders may be functions or callable objects returning
    Runs.

    Other involved constructs:

    - ``RunStore`` objects facilitate consistent access and storage (reads and
      writes to disk) of experiment metadata, run checkpoints, etc.
    - ``Tabulator`` and ``Plotter`` prepare record-based outputs.

    Trainer owns final evaluation; Experiment summarizes its saved records.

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
            │   │   ├── state.pt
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
        runs: Mapping[str, Run],
        *,
        common: Run | None = None,
        build: Callable[[Run], Run] | None = None,
        figures: Mapping[str, RecordFigure] | None = None,
        comparisons: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        channels: Iterable[type[Channel[Any, Any]]] = (),
    ) -> None:
        if not runs:
            raise ValueError("Provide named runs")

        self.runs: dict[str, Run] = {}
        for name, partial in runs.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Run names must be non-empty strings")

            fields: Run = deepcopy({**(common or {}), **partial, "name": name})
            completed = fields if build is None else build(fields)

            # names and training record session managed by the experiment
            self.runs[name] = prepare_run(
                {
                    **completed,
                    "name": name,
                    "session_name": "train",
                }
            )

        self.figures = dict(figures or {})
        self.comparisons = dict(comparisons or {})
        self.runstore = RunStore(output, metadata=metadata)

        definitions = RecordIndex(channels=(LossChannel, DurationChannel))
        definitions.register(*channels)
        for run in self.runs.values():
            if run["measure_channel"] is not None:
                definitions.register(channel_map[run["measure_channel"]])

        self.channels = definitions.channels

    def run(
        self,
        *,
        resume: bool = False,
        continue_on_error: bool = False,
        analyze: bool = True,
        progress: bool = True,
        console: bool = True,
    ) -> dict[str, Any]:
        """
        Iterate over the named run configs and perform training/evaluation.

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
            tqdm(
                total=len(specs),
                desc="Experiment",
                unit="run",
                disable=not progress,
            ) as bar,
        ):
            for spec in specs:
                run_key = self.runstore.run_key(spec)
                bar.set_postfix(run=spec["name"], seed=spec["seed"])

                # skip the run config if it's already been completed
                if self.runstore.result(spec) is not None:
                    completed.append(run_key)
                    bar.update(1)
                    continue

                try:
                    with self.runstore.attempt(spec) as directory:
                        self._execute(
                            spec,
                            directory,
                            progress=progress,
                            console=console,
                        )
                except Exception as error:
                    failures[run_key] = str(error)

                    if console:
                        err_str = f"{spec['name']}: {error}"
                        tqdm.write(err_str)

                    if not continue_on_error:
                        raise
                else:
                    completed.append(run_key)

                bar.update(1)

        result = {"completed": completed, "failures": failures}
        if (
            analyze
            and completed
            and any(spec["final_splits"] for spec in self.runs.values())
        ):
            result["summary"] = self.analyze(
                allow_partial=bool(failures),
                regenerate_runs=False,
            )

        return result

    def _execute(
        self,
        spec: Run,
        directory: Path,
        *,
        progress: bool,
        console: bool,
    ) -> None:
        """
        Build components and execute the provided run spec.
        """

        execution = deepcopy(spec)
        execution["chkpt_dir"] = str(directory / "checkpoints")
        execution["tblog_dir"] = str(directory / "tensorboard")

        # update reporting config to play nice with outer experiment logging
        reporting = execution["reporter"].setdefault("kwargs", {})
        reporting.update(
            run_label=spec["name"],
            progress_position=1,
            progress=progress and reporting.get("progress", True),
            console=console and reporting.get("console", True),
            metadata={**(reporting.get("metadata") or {}), "run": spec},
        )

        # record the runtime configuration (can be re-run later independently)
        write_json(directory / "runtime.json", execution)

        trainer_args, train_args, _ = construct_run(execution)
        trainer = Trainer(**trainer_args)

        # run training session
        trainer.train(**train_args)

        # save trainer state checkpoint after completion
        trainer.save_state(directory / "state.pt")

        # get records observed after model selection
        final = trainer.record_index.select(session="final")

        # summarize final evaluations recorded by Trainer; this is suitable for
        # .scores() because it's a single epoch snapshot
        scores = {}
        if len(final):
            scores = RecordProcessor(final).scores("final")

        # save records and scores to disk for the run attempt
        self.runstore.save(directory, trainer.record_index, scores)

        # write result
        self.write_run(trainer.record_index, directory)

    def records(self, name: str) -> RecordIndex:
        """
        Passthrough record accessor for the provided run name.
        """

        return self.runstore.records(
            self.runstore.spec(name),
            channels=self.channels,
        )

    def write_run(
        self, records: RecordIndex, output: Path, *, plots: bool = True
    ) -> None:
        """
        Write standard run artifacts and optional custom figures.

        In short, this method stores all epoch-wise training records as a
        history trace of the main session, and the final eval session (single
        epoch evaluation on marked dataloaders post validation-based model
        selection) is represented across several formats, including a final TeX
        summary table.
        """

        report = Tabulator(records)

        if len(records.select(session="train")):
            report.write(output / "history.csv", session="train")
        if len(records.select(session="final")):
            for extension in ("csv", "txt", "tex"):
                report.write(output / f"final.{extension}", session="final")

        if not plots:
            return

        # plot metric curves for the training session
        Plotter(record_index=records).write_diagnostics(output)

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
        """
        Summarize completed runs.

        If there are incomplete runs in the experiment and ``allow_partial`` is
        not enabled, this will error, requiring either 1) you set that flag,
        understanding the reported scores may be improper and unfair across
        compared settings, or 2) you simply resume the experiment, which should
        pick up and re-run all yet-to-run or failed settings automatically.

        Missing runs are rejected unless explicitly allowed.
        Score coverage
        must agree across a run group's seeds; intervals resample complete
        runs.
        Publication options are passed to the table-writing utility.
        Group/metric filters select already saved scores; they do not rerun
        evaluation or change the scoring protocol used when saving a run.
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
        write_summary(summary, output)

        if publication is not None:
            write_publication_table(summary, output, **dict(publication))

        selected = {row["variant"] for row in observations}
        references = {
            group: reference
            for group, reference in self.comparisons.items()
            if group in selected and reference in selected
        }

        if references:
            deltas = paired_differences(summary, references)
            write_summary(deltas, output / "paired-differences")

            if publication is not None:
                write_publication_table(
                    deltas,
                    output / "paired-differences",
                    rank=False,
                )

        if regenerate_runs:
            for spec in completed:
                self.write_run(
                    self.runstore.records(spec, channels=self.channels),
                    self.runstore.attempt_directory(spec),
                    plots=plots,
                )

        if plots:
            plot_run_summary(summary, output / "performance.pdf")

        return summary
