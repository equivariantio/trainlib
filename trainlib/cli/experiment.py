"""Configuration-driven execution of registered Experiment classes."""

import argparse
from typing import Any
from pathlib import Path
from argparse import _SubParsersAction

from trainlib.run import Run, Component, expand_runs, RunExpansion
from trainlib.plotters import plotter_map
from trainlib.cli.config import add_parameters, read_parameters
from trainlib.experiment import AnalysisKwargs
from trainlib.tabulators import tabulator_map
from trainlib.experiments import experiment_map
from trainlib.construction import get_cls_from_map


class ExperimentConfig[R: Run](RunExpansion[R], total=False):
    """Run configurations with shared execution and reporting settings."""

    experiment: str
    output: str
    common: R
    metadata: dict[str, Any]
    comparisons: dict[str, str]
    summary: AnalysisKwargs
    plotter: Component
    tabulator: Component


def run(
    config: ExperimentConfig[Run],
    *,
    output: str | Path | None = None,
    resume: bool = False,
    analyze_only: bool = False,
    continue_on_error: bool = False,
    quiet: bool = False,
    display: str = "auto",
    width: int | None = None,
    preview: int = 7,
) -> dict[str, Any]:
    """Execute named runs or statically regenerate run analyses.

    This function expands run groups over factors and merges in any common
    config options, ultimately passing those to a wrapper ``Experiment``.
    """
    unknown = config.keys() - ExperimentConfig.__annotations__.keys()
    if unknown:
        raise ValueError(f"Unknown experiment fields: {sorted(unknown)}")

    runs = expand_runs(config)

    for field in ("common", "metadata", "comparisons", "summary"):
        if not isinstance(config.get(field, {}), dict):
            raise ValueError(f"Experiment {field} must be a JSON object")

    directory = output if output is not None else config.get("output")
    if not isinstance(directory, (str, Path)) or not str(directory):
        raise ValueError(
            "Provide output in the configuration or with --output"
        )

    summary = dict(config.get("summary", {}))
    unknown = summary.keys() - AnalysisKwargs.__annotations__.keys()
    if unknown:
        raise ValueError(f"Unknown summary fields: {sorted(unknown)}")

    reports = {}
    for kind, registry in (
        ("plotter", plotter_map),
        ("tabulator", tabulator_map),
    ):
        component = config.get(kind, {"name": kind})
        if (
            not isinstance(component, dict)
            or component.keys() - {"name", "kwargs"}
            or not isinstance(component.get("name"), str)
            or not isinstance(component.get("kwargs", {}), dict)
        ):
            raise ValueError(f"{kind} requires name and optional kwargs")

        reports[kind] = get_cls_from_map(registry, component["name"], kind)
        reports[f"{kind}_kwargs"] = component.get("kwargs", {})

    name = config.get("experiment", "train")
    if not isinstance(name, str) or not name:
        raise ValueError("experiment must name a registered Experiment class")

    cls = get_cls_from_map(experiment_map, name, "experiment")
    experiment = cls(
        directory,
        runs,
        common=config.get("common"),
        metadata=config.get("metadata"),
        comparisons=config.get("comparisons"),
        **reports,
    )

    if analyze_only:
        return experiment.analyze(**summary)

    result = experiment.run(
        resume=resume,
        continue_on_error=continue_on_error,
        analyze=False,
        progress=not quiet,
        console=not quiet,
        display=display,
        width=width,
        preview=preview,
    )

    if result["completed"] and any(
        experiment.runstore.result(run) for run in experiment.runs.values()
    ):
        result["summary"] = experiment.analyze(
            **{
                "regenerate_runs": False,
                "allow_partial": bool(result["failures"]),
                **summary,
            }
        )

    return result


def run_from_json(
    parameters_json: str | None = None,
    parameters_file: str | None = None,
    *,
    output: str | Path | None = None,
    resume: bool = False,
    analyze_only: bool = False,
    continue_on_error: bool = False,
    quiet: bool = False,
    display: str = "auto",
    width: int | None = None,
    preview: int = 7,
) -> dict[str, Any]:
    config = read_parameters(parameters_json, parameters_file)

    return run(
        config,
        output=output,
        resume=resume,
        analyze_only=analyze_only,
        continue_on_error=continue_on_error,
        quiet=quiet,
        display=display,
        width=width,
        preview=preview,
    )


def handle_experiment(args: argparse.Namespace) -> None:
    run_from_json(
        args.parameters_json,
        args.parameters_file,
        output=args.output,
        resume=args.resume,
        analyze_only=args.analyze,
        continue_on_error=args.continue_on_error,
        quiet=args.quiet,
        display=args.display,
        width=args.width,
        preview=args.preview,
    )


def register_parser(subparsers: _SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "experiment", help="run or analyze named runs"
    )
    add_parameters(parser)
    parser.add_argument(
        "--output", help="Override the experiment output directory"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume", action="store_true", help="Skip completed runs"
    )
    mode.add_argument(
        "--analyze",
        action="store_true",
        help="Regenerate analysis without training",
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--quiet", action="store_true", help="Hide progress and console tables"
    )
    parser.add_argument(
        "--display", choices=("auto", "live", "plain"), default="auto"
    )
    parser.add_argument("--width", type=int)
    parser.add_argument("--preview", type=int, default=7)
    parser.set_defaults(func=handle_experiment)
