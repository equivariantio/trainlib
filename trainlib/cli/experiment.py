"""
Named-run experiments using the same TrainRun recipes as the train command.
"""

import argparse
from copy import deepcopy
from typing import Any, TypedDict
from pathlib import Path
from argparse import _SubParsersAction

from trainlib.run import TrainRun, Component
from trainlib.plotters import plotter_map
from trainlib.cli.config import add_parameters, read_parameters
from trainlib.experiment import AnalysisKwargs
from trainlib.tabulators import tabulator_map
from trainlib.construction import get_cls_from_map
from trainlib.experiments.train import TrainExperiment


class ExperimentConfig(TypedDict, total=False):
    """
    Named TrainRun configurations with shared settings and analysis options.
    """

    runs: dict[str, TrainRun]
    groups: dict[str, TrainRun]
    seeds: list[int]
    output: str
    common: TrainRun
    metadata: dict[str, Any]
    comparisons: dict[str, str]
    summary: AnalysisKwargs
    plotter: Component
    tabulator: Component


def _expand_runs(config: ExperimentConfig) -> dict[str, TrainRun]:
    """Read explicit runs or expand group templates across a seed list."""

    if ("runs" in config) == ("groups" in config):
        raise ValueError("Provide exactly one of runs or groups")

    field = "groups" if "groups" in config else "runs"
    templates = config["groups"] if field == "groups" else config["runs"]
    if (
        not isinstance(templates, dict)
        or not templates
        or any(
            not isinstance(name, str) or not name or not isinstance(run, dict)
            for name, run in templates.items()
        )
    ):
        raise ValueError(
            f"Experiment {field} must be a nonempty named mapping"
        )

    if field == "runs":
        if "seeds" in config:
            raise ValueError(
                "seeds requires groups; explicit runs set seed individually"
            )
        return templates

    seeds = config.get("seeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(
            type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds
        )
        or len(seeds) != len(set(seeds))
    ):
        raise ValueError(
            "Provide nonempty, distinct integer seeds in [0, 2**32)"
        )

    return {
        f"{group}-{seed}": {
            **deepcopy(template), "group": group, "seed": seed,
        }
        for group, template in templates.items()
        for seed in seeds
    }


def run(
    config: ExperimentConfig,
    *,
    output: str | Path | None = None,
    resume: bool = False,
    analyze_only: bool = False,
    continue_on_error: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    """
    Execute named runs, or regenerate analysis without constructing models.

    Common fields and each run are merged by Experiment; no JSON-specific
    build step is needed. All reportable final scores are persisted; summary
    options filter saved results and configure aggregate outputs.
    """

    unknown = config.keys() - ExperimentConfig.__annotations__.keys()
    if unknown:
        raise ValueError(f"Unknown experiment fields: {sorted(unknown)}")

    runs = _expand_runs(config)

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
    for kind, registry in (("plotter", plotter_map), ("tabulator", tabulator_map)):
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

    experiment = TrainExperiment(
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
    )

    if result["completed"] and any(
        run["final_splits"] for run in experiment.runs.values()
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
) -> dict[str, Any]:
    config = read_parameters(parameters_json, parameters_file)
    return run(
        config,
        output=output,
        resume=resume,
        analyze_only=analyze_only,
        continue_on_error=continue_on_error,
        quiet=quiet,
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
    parser.set_defaults(func=handle_experiment)
