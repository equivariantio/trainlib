"""Lightweight orchestration of independent model evaluation/update runs.

Experiments coordinate registered Run types through RunGroups.
"""

from copy import deepcopy
from typing import Any, TypedDict
from pathlib import Path
from functools import lru_cache
from collections import Counter
from collections.abc import Mapping, Iterable, Sequence

from domainlib.console import ProgressDisplay

from trainlib.run import Run, RunStore, RunConfig
from trainlib.record import RecordIndex, ReportIndex
from trainlib.channel import Channel
from trainlib.plotter import Plotter, RecordFigure
from trainlib.run_group import RunGroup
from trainlib.tabulator import Tabulator
from trainlib.utils.plot import use_style, save_figure
from trainlib.utils.config import merge_config, expansion_axes
from trainlib.utils.console import ConsoleDisplay
from trainlib.utils.analysis import (
    rollup_specs,
    ablation_summary,
    checkpoint_trials,
    trial_observations,
    ablation_publication,
)
from trainlib.utils.artifacts import read_records
from trainlib.utils.statistics import (
    summarize,
    paired_differences,
)
from trainlib.utils.record_reports import read_record_reports


class AnalysisKwargs(TypedDict, total=False):
    """Selections and output options for analyzing saved experiment scores."""

    run_groups: Sequence[str] | None
    variants: Sequence[str] | None
    seeds: Sequence[int] | None
    groups: Sequence[str] | None
    metrics: Sequence[str] | None
    allow_partial: bool
    confidence: float
    resamples: int
    random_seed: int
    publication: Mapping[str, Any] | None
    rollup: Mapping[str, Any] | None
    views: Mapping[str, Any] | None
    plots: bool
    regenerate_runs: bool
    progress: bool
    display: str
    width: int | None
    preview: int


class Experiment:
    """Execution manager for model evaluation/update experiments.

    Named RunGroups expand configurations across experiment-level axes.
    Each Run owns its preparation and execution. Experiment supplies a common
    store/display session and analyzes compatible recorded results across
    groups. Domain and observation descriptions are recorded and passed to each
    Run.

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
        groups: Mapping[str, RunGroup],
        *,
        run_common: Mapping[str, Any] | None = None,
        expand: Mapping[str, Sequence[Any]] | None = None,
        domain: Mapping[str, Any] | None = None,
        observations: Mapping[str, Any] | None = None,
        figures: Mapping[str, RecordFigure] | None = None,
        comparisons: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        channels: Iterable[type[Channel[Any, Any]]] = (),
        plotter_cls: type[Plotter] = Plotter,
        tabulator_cls: type[Tabulator] = Tabulator,
        plotter_kwargs: Mapping[str, Any] | None = None,
        tabulator_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        message = "Provide named RunGroups without '/' in names"
        if not groups:
            raise ValueError(message)

        for name, group in groups.items():
            if not isinstance(name, str) or not name or "/" in name:
                raise ValueError(message)
            if not isinstance(group, RunGroup):
                raise ValueError(message)

        input_configs = (
            ("run_common", run_common),
            ("domain", domain),
            ("observations", observations),
        )
        for label, value in input_configs:
            if value is not None and not isinstance(value, Mapping):
                raise TypeError(f"Experiment {label} must be a mapping")

        if domain and "environment" not in domain:
            raise ValueError(
                "Domain configuration requires an environment component"
            )

        self.domain = deepcopy(dict(domain or {}))
        self.observations = deepcopy(dict(observations or {}))
        self.groups = dict(groups)
        self.expansion = expansion_axes(expand)

        defaults = {}
        if self.domain.get("environment") is not None:
            defaults["environment"] = self.domain["environment"]
        if observations is not None:
            defaults["observations"] = self.observations

        self.run_common = merge_config(defaults, run_common or {})
        if not isinstance(self.run_common, dict):
            raise ValueError("Experiment run_common must resolve to a mapping")

        self.group_runs: dict[str, list[Run[Any]]] = {}
        for name, group in self.groups.items():
            self.group_runs[name] = group.expand(
                name,
                self.expansion,
                common=self.run_common,
            )
        self.runs: dict[str, RunConfig] = {}
        for runs in self.group_runs.values():
            for run in runs:
                self.runs[run.config["name"]] = run.config

        for cls, base in ((plotter_cls, Plotter), (tabulator_cls, Tabulator)):
            if not isinstance(cls, type) or not issubclass(cls, base):
                raise TypeError(f"Provide a {base.__name__} subclass")

        self.plotter_cls = plotter_cls
        self.tabulator_cls = tabulator_cls
        self.plotter_kwargs = merge_config(
            plotter_cls.domain_defaults(self.domain),
            dict(plotter_kwargs or {}),
        )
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
        self.runstore = RunStore[RunConfig](output, metadata=metadata)

        definitions = RecordIndex(channels=channels)
        for runs in self.group_runs.values():
            for run in runs:
                definitions.register(*run.channels())

        self.channels = definitions.channels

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
                progress_path=self.runstore.output / "web",
            ) as output,
        ):
            output.show_progress = progress
            output.show_metrics = console
            output.set_runs(specs)
            for name, group in self.groups.items():
                result = group.execute(
                    self.group_runs[name],
                    self.runstore,
                    output=output,
                    write_run=self.write_run,
                    load_records=read_record_reports,
                    progress=progress,
                    console=console,
                    continue_on_error=continue_on_error,
                )
                completed.extend(result["completed"])
                failures.update(result["failures"])

            result = {"completed": completed, "failures": failures}

        if (
            analyze
            and completed
            and any(self.runstore.result(spec) for spec in self.runs.values())
        ):
            result["summary"] = self.analyze(
                allow_partial=bool(failures),
                regenerate_runs=False,
                progress=progress or console,
                display=display,
                width=width,
                preview=preview,
            )

        return result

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
        if isinstance(records, ReportIndex) and self._needs_archive(plots):
            records = read_records(
                Path(output) / "records.json", records.channels
            )
        tabulator = self.tabulator_cls(
            record_index=records, **self.tabulator_kwargs
        )
        tabulator.write_run(output)

        if not plots:
            return

        plotter = self.plotter_cls(record_index=records, **self.plotter_kwargs)
        plotter.write_run(output)

        # create and save any custom figures
        with use_style():
            for name, figure in self.figures.items():
                save_figure(figure(records), output / f"{name}.pdf")

    def _needs_archive(self, plots: bool) -> bool:
        return self.tabulator_cls.requires_full_records or (
            plots
            and (bool(self.figures) or self.plotter_cls.requires_full_records)
        )

    def analyze(
        self,
        *,
        run_groups: Sequence[str] | None = None,
        variants: Sequence[str] | None = None,
        seeds: Sequence[int] | None = None,
        groups: Sequence[str] | None = None,
        metrics: Sequence[str] | None = None,
        allow_partial: bool = False,
        confidence: float = 0.95,
        resamples: int = 2000,
        random_seed: int = 0,
        publication: Mapping[str, Any] | None = None,
        rollup: Mapping[str, Any] | None = None,
        views: Mapping[str, Any] | None = None,
        plots: bool = True,
        regenerate_runs: bool = True,
        progress: bool = True,
        display: str = "auto",
        width: int | None = None,
        preview: int = 7,
    ) -> dict[str, Any]:
        """Summarize completed runs.

        If there are incomplete runs in the experiment and ``allow_partial`` is
        not enabled, this will error, requiring either 1) you set that flag,
        understanding the reported scores may be improper and unfair across
        compared settings, or 2) you simply resume the experiment, which should
        pick up and re-run all yet-to-run or failed settings automatically.

        On resampling:

        """
        with ProgressDisplay(
            title="Post-processing",
            mode=display,
            enabled=progress,
            width=width,
            preview=preview,
        ) as reporting:
            with reporting.phase("Selecting runs"):
                factor = None
                if rollup is not None:
                    if (
                        set(rollup) - {"factor", "reduction"}
                        or rollup.get("reduction", "mean") != "mean"
                    ):
                        raise ValueError(
                            "Roll-up accepts factor and reduction='mean'"
                        )

                    factor = rollup.get("factor")
                    if not isinstance(factor, str) or not factor:
                        raise ValueError(
                            "Roll-up requires an expansion factor"
                        )

                if views is not None and set(views) - {
                    "reference",
                    "labels",
                    "metrics",
                    "publication",
                }:
                    raise ValueError(
                        "View reporting accepts reference, labels, metrics "
                        "and publication"
                    )

                specs = self.runstore.select(
                    run_groups=run_groups,
                    variants=None if factor else variants,
                    seeds=seeds,
                    verify=self.runs.values(),
                )
                originals = {spec["name"]: spec for spec in specs}
                if factor:
                    specs = rollup_specs(specs, factor)
                    if variants is not None:
                        available = {spec["variant"] for spec in specs}
                        if not variants or set(variants) - available:
                            raise ValueError(
                                "Select known, nonempty roll-up variants"
                            )

                        specs = [
                            spec
                            for spec in specs
                            if spec["variant"] in variants
                        ]

            completed, attempts, results, missing = [], {}, {}, []
            with reporting.phase(
                "Loading results", total=len(specs), unit="runs"
            ) as task:
                for spec in specs:
                    name = spec["name"]
                    reporting.detail(task, name)
                    original = originals[name]
                    directory = self.runstore.attempt_directory(
                        original, validate=False
                    )
                    if directory is None:
                        missing.append(self.runstore.run_key(spec))
                    else:
                        result = self.runstore.check(directory, original)
                        completed.append(spec)
                        attempts[name] = directory
                        results[name] = self.runstore.scores(result["scores"])

                    reporting.advance(task)

            with reporting.phase("Summarizing metrics"):
                if missing and not allow_partial:
                    raise ValueError(
                        f"Incomplete runs: {missing}; "
                        "resume or allow_partial=True"
                    )

                trials = [(spec, results.get(spec["name"])) for spec in specs]
                ablations, view_references = [], {}
                if views is not None:
                    trials, ablations, view_references = checkpoint_trials(
                        specs, results, views.get("reference", "full")
                    )

                observations, incomplete = trial_observations(
                    trials,
                    factor=factor,
                    groups=groups,
                    metrics=metrics,
                    allow_partial=allow_partial,
                )
                if not observations:
                    raise ValueError("No completed observations")

                statistics = summarize(
                    observations,
                    confidence=confidence,
                    resamples=resamples,
                    random_seed=random_seed,
                )
                summary = {
                    **statistics,
                    "metadata": self.runstore.metadata,
                    "missing_runs": missing,
                    "incomplete_blocks": incomplete,
                    "rollup": None if rollup is None else dict(rollup),
                }
            output = self.runstore.output / "analysis"

            with reporting.phase("Summary tables"):
                report = self.tabulator_cls(
                    record_index=RecordIndex(channels=self.channels),
                    **self.tabulator_kwargs,
                )
                report.write_summary(summary, output)
                if publication is not None:
                    report.write_publication(
                        summary, output, **dict(publication)
                    )

            if ablations:
                with reporting.phase("Checkpoint ablations"):
                    view_rows, _ = trial_observations(
                        ablations,
                        factor=factor,
                        groups=groups,
                        metrics=views.get("metrics", metrics),
                        allow_partial=allow_partial,
                    )
                    view_summary = summarize(
                        view_rows,
                        confidence=confidence,
                        resamples=resamples,
                        random_seed=random_seed,
                    )
                    view_summary = ablation_summary(
                        view_summary, view_references
                    )
                    report.write_summary(view_summary, output / "ablations")
                    if publication is not None:
                        report.write_publication(
                            view_summary,
                            output / "ablations",
                            **ablation_publication(
                                publication, views, view_summary
                            ),
                        )

            selected = {row["variant"] for row in observations}
            references = {
                group: reference
                for group, reference in self.comparisons.items()
                if group in selected and reference in selected
            }

            if references:
                with reporting.phase("Paired comparisons"):
                    deltas = paired_differences(summary, references)
                    report.write_summary(deltas, output / "paired-differences")

                    if publication is not None:
                        report.write_publication(
                            deltas,
                            output / "paired-differences",
                            **{**dict(publication), "rank": False},
                        )

            if regenerate_runs:
                with reporting.phase(
                    "Run reports", total=len(completed), unit="runs"
                ) as task:
                    needs_archive = self._needs_archive(plots)
                    for spec in completed:
                        reporting.detail(task, spec["name"])
                        directory = attempts[spec["name"]]
                        archive = directory / "records.json"
                        if needs_archive:
                            records = read_records(archive, self.channels)
                        else:
                            records = read_record_reports(
                                archive,
                                channels=self.channels,
                                include_final=plots,
                            )

                        self.write_run(records, directory, plots=plots)
                        reporting.advance(task)

            if plots:
                with reporting.phase("Performance figures"):
                    plotter = self.plotter_cls(
                        record_index=RecordIndex(channels=self.channels),
                        **self.plotter_kwargs,
                    )
                    if publication and publication.get("method_labels"):
                        plotter.method_labels = {
                            **publication["method_labels"],
                            **plotter.method_labels,
                        }

                    plotter.write_summary(summary, output)
                    retained = {
                        (row["variant"], row["seed"]) for row in observations
                    }
                    selected_runs = {
                        spec["name"]: spec
                        for spec in completed
                        if (spec["variant"], spec["seed"]) in retained
                    }

                comparison_groups = {}
                for name, spec in selected_runs.items():
                    members = comparison_groups.setdefault(
                        spec["run_group"], {}
                    )
                    members[name] = spec

                overall_plan = plotter.comparison_runs(selected_runs)
                group_plans = {
                    group: plotter.comparison_runs(members)
                    for group, members in comparison_groups.items()
                }
                plans = [overall_plan, *group_plans.values()]
                cache_size = 8
                future = Counter()
                cache = {}
                planned_loads = all(plan is not None for plan in plans)
                if planned_loads:
                    for plan in plans:
                        future.update(set(plan or ()))

                def comparison_records(name):
                    archive = attempts[name] / "records.json"
                    records = read_record_reports(archive, self.channels)
                    return plotter.comparison_records(records)

                recent_records = lru_cache(maxsize=cache_size)(
                    comparison_records
                )

                def load_comparison(name):
                    if plotter.requires_full_records:
                        return read_records(
                            attempts[name] / "records.json", self.channels
                        )
                    if not planned_loads:
                        return recent_records(name)
                    if name in cache:
                        return cache[name]

                    records = comparison_records(name)

                    if future[name] > 0 and len(cache) < cache_size:
                        cache[name] = records

                    return records

                def write_comparison(runs, directory, planned, *, parent=None):
                    if planned_loads and planned is not None:
                        future.subtract(set(planned))
                    with reporting.phase(
                        "Comparison figures",
                        total=None if planned is None else len(planned),
                        unit="runs loaded",
                        parent=parent,
                    ) as task:

                        def load_records(name):
                            reporting.detail(task, name)
                            records = load_comparison(name)
                            reporting.advance(task)
                            return records

                        plotter.write_comparison(runs, load_records, directory)

                    for name in tuple(cache):
                        if future[name] <= 0:
                            del cache[name]

                write_comparison(selected_runs, output, overall_plan)

                with reporting.phase(
                    "Run-group figures",
                    total=len(comparison_groups),
                    unit="groups",
                ) as task:
                    for group_name, members in comparison_groups.items():
                        reporting.detail(task, group_name)
                        variants = {
                            spec["variant"] for spec in members.values()
                        }
                        group_summary = {
                            **statistics,
                            "rows": [
                                row
                                for row in statistics["rows"]
                                if row["variant"] in variants
                            ],
                        }
                        group_output = output / "run-groups" / group_name
                        plotter.write_summary(group_summary, group_output)
                        write_comparison(
                            members,
                            group_output,
                            group_plans[group_name],
                            parent=task,
                        )
                        reporting.advance(task)

            return summary
