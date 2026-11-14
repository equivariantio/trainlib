"""Configuration-driven coordination of registered Run types."""

import argparse
from copy import deepcopy
from typing import Any, TypedDict
from pathlib import Path
from argparse import _SubParsersAction

from trainlib.run import Component, RunConfig
from trainlib.runs import run_map
from trainlib.plotters import plotter_map
from trainlib.cli.config import (
    add_parameters,
    read_reference,
    read_parameters,
    _overlay_reference,
)
from trainlib.experiment import Experiment, AnalysisKwargs
from trainlib.run_groups import run_group_map
from trainlib.tabulators import tabulator_map
from trainlib.construction import get_cls_from_map, _prepare_component
from trainlib.utils.config import merge_config


class RunGroupConfig(TypedDict, total=False):
    """One execution type with common configuration and named variants."""

    run: str
    common: RunConfig
    variants: dict[str, RunConfig]
    expand: dict[str, list[Any]]
    execution: Component


class FileReference(TypedDict):
    """Path to a JSON/TOML document, relative to a parent config file."""

    file: str


class ExperimentConfig(TypedDict, total=False):
    """Named run groups sharing an output root and default seed schedule."""

    output: str
    run_common: RunConfig
    group_common: RunGroupConfig
    expand: dict[str, list[Any]]
    groups: dict[str, RunGroupConfig | FileReference]
    domain: dict[str, Any] | FileReference
    observations: dict[str, Any]
    metadata: dict[str, Any]
    comparisons: dict[str, str]
    summary: AnalysisKwargs
    plotter: Component
    tabulator: Component


def resolve_config(
    config: ExperimentConfig, *, base_dir: str | Path = "."
) -> ExperimentConfig:
    """Resolve group/domain file references as native config structure.

    This function is an experiment-level handler for reading run group files,
    calling the recursive ``read_reference`` resolver for any run group file
    paths in ``config``.
    """
    config = deepcopy(config)
    unknown = config.keys() - ExperimentConfig.__annotations__.keys()
    if unknown:
        raise ValueError(f"Unknown experiment fields: {sorted(unknown)}")

    descriptions = config.get("groups")
    if not isinstance(descriptions, dict) or not descriptions:
        raise ValueError("Provide named run groups")

    config["groups"] = {
        name: read_reference(description, base_dir)
        for name, description in descriptions.items()
    }
    if "domain" in config:
        config["domain"] = read_reference(config["domain"], base_dir)

    for name in ("domain", "observations", "run_common", "group_common"):
        if not isinstance(config.get(name, {}), dict):
            raise ValueError(f"Experiment {name} must be a mapping")

    defaults = config.get("domain", {}).get("experiment", {})
    allowed_defaults = {
        "run_common",
        "group_common",
        "observations",
        "summary",
        "plotter",
        "tabulator",
    }
    if not isinstance(defaults, dict) or defaults.keys() - allowed_defaults:
        raise ValueError(
            "Supported defaults: run_common, group_common, observations, "
            "summary, plotter, tabulator"
        )

    for key, value in defaults.items():
        if key in config:
            config[key] = (
                _overlay_reference(value, config[key])
                if key == "group_common"
                else merge_config(value, config[key])
            )
        else:
            config[key] = deepcopy(value)

    group_common = config.get("group_common", {})
    if (
        not isinstance(group_common, dict)
        or group_common.keys() - RunGroupConfig.__annotations__.keys()
    ):
        raise ValueError(
            "group_common must contain RunGroup configuration fields"
        )

    for name, description in config["groups"].items():
        # keep common/variant Run directives deferred until RunGroup expansion
        config["groups"][name] = _overlay_reference(group_common, description)

    return config


def prepare_experiment(
    config: ExperimentConfig,
    *,
    output: str | Path | None = None,
    base_dir: str | Path = ".",
) -> tuple[Experiment, ExperimentConfig]:
    """Resolve and expand the provided experiment config."""
    config = resolve_config(config, base_dir=base_dir)
    descriptions = config["groups"]
    groups = {}
    for name, description in descriptions.items():
        if not isinstance(description, dict) or (
            description.keys() - RunGroupConfig.__annotations__.keys()
        ):
            raise ValueError(f"Invalid run group configuration: {name}")

        run_name = merge_config(None, description.get("run", "train"))
        cls = get_cls_from_map(run_map, run_name, "run")
        execution = merge_config(
            None, description.get("execution", {"name": "serial"})
        )
        _prepare_component(execution, run_group_map, "execution")
        group_cls = get_cls_from_map(
            run_group_map, execution["name"], "run group execution"
        )

        execution_kwargs = execution["kwargs"]
        reserved = {"run_cls", "variants", "common", "expand", "build"}
        if execution_kwargs.keys() & reserved:
            raise ValueError(
                "Execution kwargs cannot override run group configuration"
            )

        groups[name] = group_cls(
            cls,
            description.get("variants"),
            common=description.get("common"),
            expand=merge_config(None, description.get("expand")),
            **execution_kwargs,
        )

    for field in ("metadata", "comparisons", "summary"):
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

    report_registries = (
        ("plotter", plotter_map),
        ("tabulator", tabulator_map),
    )
    reports = {}
    for kind, registry in report_registries:
        component = config.get(kind, {"name": kind})
        if not isinstance(component, dict) or component.keys() - {
            "name",
            "kwargs",
        }:
            raise ValueError(f"{kind} requires name and optional kwargs")

        component_name = component.get("name")
        component_kwargs = component.get("kwargs", {})
        if not isinstance(component_name, str) or not isinstance(
            component_kwargs, dict
        ):
            raise ValueError(f"{kind} requires name and optional kwargs")

        reports[f"{kind}_cls"] = get_cls_from_map(
            registry, component_name, kind
        )
        reports[f"{kind}_kwargs"] = component_kwargs

    experiment = Experiment(
        directory,
        groups,
        run_common=config.get("run_common"),
        expand=config.get("expand"),
        domain=config.get("domain"),
        observations=config.get("observations"),
        metadata=config.get("metadata"),
        comparisons=config.get("comparisons"),
        **reports,
    )
    return experiment, config


def run(
    config: ExperimentConfig,
    *,
    output: str | Path | None = None,
    base_dir: str | Path = ".",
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
    experiment, config = prepare_experiment(
        config, output=output, base_dir=base_dir
    )
    summary = config.get("summary", {})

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
        base_dir=(
            Path(parameters_file).resolve().parent
            if parameters_file
            else Path.cwd()
        ),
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
        "--display",
        choices=("auto", "live", "inline", "plain"),
        default="auto",
    )
    parser.add_argument("--width", type=int)
    parser.add_argument("--preview", type=int, default=7)
    parser.set_defaults(func=handle_experiment)
