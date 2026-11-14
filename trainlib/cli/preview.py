"""Summaries of experiment setups and constituent run configurations."""

import json
import argparse
from copy import deepcopy
from typing import Any
from pathlib import Path
from argparse import _SubParsersAction
from collections.abc import Mapping, Sequence

from rich.text import Text
from rich.table import Table
from rich.pretty import Pretty
from rich.console import Console

from trainlib.run import Run, RunConfig
from trainlib.run_group import RunGroup
from trainlib.cli.config import add_parameters, read_parameters
from trainlib.utils.config import merge_config
from trainlib.cli.experiment import (
    RunGroupConfig,
    ExperimentConfig,
    prepare_experiment,
)


def _run_axes(runs: Sequence[RunConfig]) -> dict[str, list[Any]]:
    """Collect choices from the factors of concrete runs."""
    axes = {}
    for run in runs:
        for field, value in run["factors"].items():
            choices = axes.setdefault(field, {})
            choices[json.dumps(value, sort_keys=True)] = value

    return {field: list(choices.values()) for field, choices in axes.items()}


def _group_summary(
    group: RunGroup,
    runs: Sequence[Run],
    description: RunGroupConfig,
) -> dict[str, Any]:
    configs = [deepcopy(run.config) for run in runs]
    execution = merge_config(
        None, description.get("execution", {"name": "serial"})
    )
    options = execution.setdefault("kwargs", {})
    for field in ("max_workers", "threads_per_worker", "imports"):
        if hasattr(group, field):
            options[field] = getattr(group, field)

    return {
        "run": merge_config(None, description.get("run", "train")),
        "run_type": f"{group.run_cls.__module__}:{group.run_cls.__qualname__}",
        "execution": execution,
        "configurations": len({config["variant"] for config in configs}),
        "seeds": sorted({config["seed"] for config in configs}),
        "expand": _run_axes(configs),
        "runs": configs,
    }


def preview(
    config: ExperimentConfig,
    *,
    output: str | Path | None = None,
    base_dir: str | Path = ".",
) -> dict[str, Any]:
    """Prepare a serializable summary from the provided experiment config.

    Config counts include manually listed variants, as well as any expanded
    variants prior to top-level seed replication. The final reported run counts
    include concrete seeded trial that would be run under the standard
    experiment launcher.
    """
    experiment, resolved = prepare_experiment(
        config, output=output, base_dir=base_dir
    )
    groups = {}
    for name, group in experiment.groups.items():
        groups[name] = _group_summary(
            group, experiment.group_runs[name], resolved["groups"][name]
        )

    return {
        "output": str(experiment.runstore.output),
        "counts": {
            "groups": len(groups),
            "configurations": sum(
                group["configurations"] for group in groups.values()
            ),
            "runs": sum(len(g["runs"]) for g in groups.values()),
        },
        "domain": deepcopy(experiment.domain),
        "observations": deepcopy(experiment.observations),
        "metadata": deepcopy(experiment.runstore.metadata),
        "groups": groups,
    }


def _summary_table(groups: Mapping[str, Any]) -> Table:
    table = Table(box=None, padding=(0, 1))
    table.add_column("Group", no_wrap=True, overflow="ellipsis")
    table.add_column("Run type", no_wrap=True, overflow="ellipsis")
    table.add_column("Execution")
    table.add_column("Configs", justify="right")
    table.add_column("Seeds", justify="right")
    table.add_column("Runs", justify="right")
    for name, group in groups.items():
        execution = group["execution"]
        label = execution["name"]
        workers = execution["kwargs"].get("max_workers")
        if workers is not None:
            label += f" ({workers} workers)"
        table.add_row(
            Text(name),
            Text(group["run"]),
            Text(label),
            str(group["configurations"]),
            str(len(group["seeds"])),
            str(len(group["runs"])),
        )

    return table


def _run_examples(runs: Sequence[RunConfig]) -> Table:
    table = Table(box=None, padding=(0, 1))
    table.add_column("Run")
    table.add_column("Seed", justify="right")
    table.add_column("Factors")
    for run in runs[:3]:
        factors = {
            key: value
            for key, value in run["factors"].items()
            if key != "seed"
        }
        table.add_row(
            Text(run["name"]),
            str(run["seed"]),
            Text(json.dumps(factors, ensure_ascii=False)),
        )

    omitted = len(runs) - min(3, len(runs))
    if omitted:
        table.caption = f"{omitted} more runs"

    return table


def _print_details(summary: Mapping[str, Any], console: Console) -> None:
    for field in ("domain", "observations", "metadata"):
        if summary[field]:
            console.print(Text(field.capitalize(), style="bold"))
            console.print(
                Pretty(summary[field], max_length=10, max_string=120)
            )

    for name, group in summary["groups"].items():
        console.print()
        console.print(Text(name, style="bold"))
        console.print(Text(group["run_type"], style="dim"))
        settings = {
            "execution": group["execution"],
            "expand": group["expand"],
        }
        console.print(Pretty(settings, max_length=10, max_string=120))
        console.print(_run_examples(group["runs"]))


def print_preview(
    summary: Mapping[str, Any],
    *,
    details: bool = False,
    console: Console | None = None,
) -> None:
    """Write an experiment summary to the console."""
    console = console or Console()
    console.print(Text("Experiment preview", style="bold"))
    console.print()

    console.print(Text("Paths", style="bold"))
    if "source" in summary:
        console.print(Text(f"├─ source :: {str(summary['source'])}"))
    console.print(Text(f"├─ output :: {summary['output']}"))
    console.print()

    console.print(Text("Counts", style="bold"))
    counts = summary["counts"]
    totals = (
        f"Groups {counts['groups']} · "
        f"Configurations {counts['configurations']} · Runs {counts['runs']}"
    )
    console.print(Text(totals))
    console.print()

    console.print(_summary_table(summary["groups"]))
    if details:
        console.print()
        _print_details(summary, console)


def handle_preview(args: argparse.Namespace) -> None:
    if args.width is not None and args.width < 20:
        raise ValueError("Console width must be at least 20")

    config = read_parameters(args.parameters_json, args.parameters_file)
    path = (
        Path(args.parameters_file).resolve() if args.parameters_file else None
    )
    summary = preview(
        config,
        output=args.output,
        base_dir=path.parent if path is not None else Path.cwd(),
    )
    summary["source"] = str(path) if path is not None else "Inline JSON"
    if args.format == "json":
        print(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
        )
    else:
        print_preview(
            summary, details=args.details, console=Console(width=args.width)
        )


def register_parser(subparsers: _SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "preview", help="summarize concrete experiment groups and runs"
    )
    add_parameters(parser)
    parser.add_argument(
        "--output", help="Override the experiment output directory"
    )
    parser.add_argument("--format", choices=("table", "json"), default="table")
    parser.add_argument(
        "--details",
        action="store_true",
        help="Show axes, settings, and sample run names",
    )
    parser.add_argument("--width", type=int, help="Console table width")
    parser.set_defaults(func=handle_preview)
