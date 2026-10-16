"""Named-run experiments using the same Run recipes as the train command."""

import argparse
from typing import Any, Required, TypedDict
from pathlib import Path
from argparse import _SubParsersAction

from trainlib.run import Run
from trainlib.analysis import AnalysisKwargs, ExperimentAnalysis
from trainlib.channels import TRAINING_CHANNELS
from trainlib.measures import channel_map
from trainlib.experiment import Experiment
from trainlib.cli.config import read_parameters, add_parameters


class AnalysisConfig(TypedDict, total=False):
    """JSON-compatible selections for the default ExperimentAnalysis."""

    channel: str | None
    scopes: list[str]
    comparisons: dict[str, str]


class ExperimentConfig(TypedDict, total=False):
    """Named Run configurations with shared settings and analysis options."""

    runs: Required[dict[str, Run]]
    output: str
    common: Run
    metadata: dict[str, Any]
    analysis: AnalysisConfig
    summary: AnalysisKwargs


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
    build step is needed. Analysis selects registered channels and score
    groups. Summary options configure the existing analyze method.
    """

    unknown = config.keys() - ExperimentConfig.__annotations__.keys()
    if unknown:
        raise ValueError(f"Unknown experiment fields: {sorted(unknown)}")

    runs = config.get("runs")
    if (
        not isinstance(runs, dict)
        or not runs
        or any(not isinstance(value, dict) for value in runs.values())
    ):
        raise ValueError(
            "Experiment requires a nonempty mapping of named Runs"
        )

    for field in ("common", "metadata", "analysis", "summary"):
        if not isinstance(config.get(field, {}), dict):
            raise ValueError(f"Experiment {field} must be a JSON object")

    directory = output if output is not None else config.get("output")
    if not isinstance(directory, (str, Path)) or not str(directory):
        raise ValueError(
            "Provide output in the configuration or with --output"
        )

    analysis_config = dict(config.get("analysis", {}))
    summary = dict(config.get("summary", {}))
    for values, fields, label in (
        (analysis_config, AnalysisConfig.__annotations__, "analysis"),
        (summary, AnalysisKwargs.__annotations__, "summary"),
    ):
        unknown = values.keys() - fields.keys()
        if unknown:
            raise ValueError(f"Unknown {label} fields: {sorted(unknown)}")

    channels = {c.name: c for c in (*TRAINING_CHANNELS, *channel_map.values())}
    channel = analysis_config.pop("channel", None)

    if channel is not None and (
        not isinstance(channel, str) or channel not in channels
    ):
        raise ValueError(f"Analysis channel must be one of {list(channels)}")

    analysis = ExperimentAnalysis(
        channel=channels[channel] if channel is not None else None,
        **analysis_config,
    )
    experiment = Experiment(
        directory,
        runs,
        common=config.get("common"),
        metadata=config.get("metadata"),
        analysis=analysis,
        channels=channels.values(),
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

    if result["completed"]:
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
