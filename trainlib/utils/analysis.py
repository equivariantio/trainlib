"""Preparation utilities for seed-wise summaries of trial/checkpoint views."""

import json
from typing import Any
from collections import defaultdict
from collections.abc import Mapping, Sequence

from trainlib.utils.config import merge_config, expansion_name
from trainlib.utils.statistics import paired_differences, score_observations

type Trial = tuple[Mapping[str, Any], Mapping[str, Mapping[str, float]] | None]


def rollup_specs(specs: Sequence[Mapping], factor: str) -> list[dict]:
    """Remove one expansion coordinate from report identities.

    All other expansion choices remain separate methods.
    """
    axes = defaultdict(dict)
    for spec in specs:
        if factor not in spec.get("factors", {}):
            raise ValueError(
                f"Roll-up factor {factor!r} is not expanded in {spec['name']}"
            )

        if "base_variant" not in spec:
            raise ValueError(
                "Roll-up requires the declared base_variant identity"
            )

        for path, value in spec["factors"].items():
            choices = axes[spec["run_group"]].setdefault(path, [])
            serialized = [json.dumps(item, sort_keys=True) for item in choices]
            if json.dumps(value, sort_keys=True) not in serialized:
                choices.append(value)

    result = []
    for spec in specs:
        choices = {k: v for k, v in spec["factors"].items() if k != factor}
        label = expansion_name(
            spec["base_variant"], choices, axes[spec["run_group"]]
        )
        result.append({**spec, "variant": f"{spec['run_group']}/{label}"})

    return result


def checkpoint_trials(
    specs: Sequence[Mapping], results: Mapping, reference: str
) -> tuple[list[Trial], list[Trial], dict[str, str]]:
    """Prepare canonical predictions and same-checkpoint views.

    "Views" are intentional augmentations of a fixed model checkpoint,
    primarily for the purpose of controlled ablations.
    """
    core, ablations, references = [], [], {}
    for spec in specs:
        scores = results.get(spec["name"])
        views = spec.get("views")
        if not views:
            core.append((spec, scores))
            continue

        if reference not in views:
            raise ValueError(
                f"Missing checkpoint reference {reference!r}: {spec['name']}"
            )

        coverage = None
        for view in views:
            selected = None
            if scores is not None:
                selected = {
                    scope.rsplit("/", 1)[0]: values
                    for scope, values in scores.items()
                    if scope.endswith(f"/{view}")
                }

            if scores is not None and not selected:
                raise ValueError(
                    f"No scores for checkpoint view {spec['name']}/{view}"
                )

            if selected is not None:
                keys = {
                    (scope, metric)
                    for scope, values in selected.items()
                    for metric in values
                }
                if coverage is not None and coverage != keys:
                    raise ValueError(
                        "Inconsistent checkpoint metric coverage: "
                        f"{spec['name']}"
                    )
                coverage = keys

            if view == reference:
                core.append((spec, selected))

            variant = f"{spec['variant']}/{view}"
            ablations.append(({**spec, "variant": variant}, selected))
            if view != reference:
                references[variant] = f"{spec['variant']}/{reference}"

    return core, ablations, references


def trial_observations(
    trials: Sequence[Trial],
    *,
    factor: str | None = None,
    groups: Sequence[str] | None = None,
    metrics: Sequence[str] | None = None,
    allow_partial: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Average subtask blocks within seed before seed aggregation.

    "Overall" is the equal-weight mean of subtask metrics. Partial analysis
    discards an entire incomplete method/seed block.
    """
    if factor is None:
        results = [
            (spec["variant"], spec["seed"], scores)
            for spec, scores in trials
            if scores is not None
        ]
        return score_observations(results, groups=groups, metrics=metrics), []

    expected, blocks = defaultdict(set), defaultdict(dict)
    for spec, scores in trials:
        task = spec["factors"][factor]
        if (
            not isinstance(task, str)
            or not task
            or "/" in task
            or task == "overall"
        ):
            raise ValueError(
                "Roll-up values must be names without '/' other than overall"
            )

        variant, seed = spec["variant"], spec["seed"]
        expected[variant].add(task)
        block = blocks[variant, seed]
        if task in block:
            raise ValueError(
                f"Duplicate subtask trial: {variant}/{seed}/{task}"
            )

        block[task] = scores

    observations, incomplete, coverage = [], [], {}
    for (variant, seed), tasks in blocks.items():
        present = {task for task, score in tasks.items() if score is not None}
        absent = expected[variant] - present
        if absent:
            incomplete.append(
                {"variant": variant, "seed": seed, "subtasks": sorted(absent)}
            )
            continue

        rows = _rollup_block(
            variant, seed, tasks, groups=groups, metrics=metrics
        )
        keys = {(row["scope"], row["metric"]) for row in rows}
        if keys != coverage.setdefault(variant, keys):
            raise ValueError(f"Inconsistent rolled-up metrics for {variant}")

        observations.extend(rows)

    if incomplete and not allow_partial:
        raise ValueError(f"Incomplete subtask blocks: {incomplete}")

    return observations, incomplete


def _rollup_block(variant, seed, tasks, *, groups, metrics):
    rows, coverage, totals = [], None, defaultdict(list)
    for task, scores in tasks.items():
        selected = score_observations(
            [(variant, seed, scores)], groups=groups, metrics=metrics
        )
        keys = {(row["scope"], row["metric"]) for row in selected}
        if coverage is not None and keys != coverage:
            raise ValueError(
                f"Inconsistent subtask metrics for {variant}/{seed}"
            )

        coverage = keys
        for row in selected:
            totals[row["scope"], row["metric"]].append(row["value"])
            rows.append({**row, "scope": f"{row['scope']}/{task}"})

    for (scope, metric), values in totals.items():
        rows.append(
            {
                "variant": variant,
                "seed": seed,
                "scope": f"{scope}/overall",
                "metric": metric,
                "value": sum(values) / len(values),
            }
        )

    return rows


def ablation_summary(summary: Mapping, references: Mapping[str, str]) -> dict:
    """Add paired, per-seed changes from each checkpoint's full prediction."""
    differences = paired_differences(summary, references)
    names = {
        f"{view} minus {parent}": view for view, parent in references.items()
    }
    rows = list(summary["rows"])
    rows.extend(
        [
            {
                **row,
                "variant": names[row["variant"]],
                "metric": f"delta/{row['metric']}",
            }
            for row in differences["rows"]
        ]
    )

    # the reference is a baseline w/ zero change, having the same seed coverage
    parents = set(references.values())
    rows.extend(
        [
            {
                **row,
                "metric": f"delta/{row['metric']}",
                "mean": 0.0,
                "std": 0.0 if row["n_seeds"] > 1 else None,
                "values": [0.0] * row["n_seeds"],
                "ci_low": 0.0 if row["n_seeds"] > 1 else None,
                "ci_high": 0.0 if row["n_seeds"] > 1 else None,
            }
            for row in summary["rows"]
            if row["variant"] in parents
        ]
    )

    return {**summary, "rows": rows, "references": references}


def ablation_publication(
    publication: Mapping, views: Mapping, summary: Mapping
) -> dict:
    """Add method labels and metric selection to the provided table."""
    options = dict(publication)
    options.pop("methods", None)
    view_options = views.get("publication", {})
    options = merge_config(options, view_options)
    labels = dict(options.get("method_labels", {}))
    metrics = dict(options.get("metric_labels", {}))
    for row in summary["rows"]:
        method, view = row["variant"].rsplit("/", 1)
        label = views.get("labels", {}).get(view, view)
        labels.setdefault(
            row["variant"], f"{labels.get(method, method)} ({label})"
        )

        metric = row["metric"]
        if metric.startswith("delta/"):
            base = metric.removeprefix("delta/")
            metrics.setdefault(metric, f"Delta {metrics.get(base, base)}")

    options.update(
        method_labels=labels,
        metric_labels=metrics,
        rank=view_options.get("rank", False),
    )
    available = {row["metric"] for row in summary["rows"]}
    selected = view_options.get(
        "metrics", views.get("metrics", options.get("metrics"))
    )
    if selected is None:
        selected = dict.fromkeys(
            row["metric"]
            for row in summary["rows"]
            if not row["metric"].startswith("delta/")
        )

    options["metrics"] = [
        column
        for metric in selected
        for column in (metric, f"delta/{metric}")
        if column in available
    ]

    return options
