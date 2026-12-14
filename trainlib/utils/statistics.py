"""Statistics helpers for training runs."""

from typing import Any
from collections.abc import Mapping, Iterable, Sequence

import numpy as np


def score_observations(
    results: Iterable[tuple[str, int, Mapping[str, Mapping[str, float]]]],
    *,
    groups: Sequence[str] | None = None,
    metrics: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Convert (run group, seed, scores) results into statistical observations.

    Note: full score coverage has to be consistent within each run group before
    filtering is applied, otherwise an error is thrown. Within the
    statistics/table schema, run groups are called "variants" and data groups
    (e.g., a collection of metrics produced under an "eval" phase) are called
    "scopes."
    """
    rows, coverage = [], {}
    for run_group, seed, scores in results:
        keys = {
            (group, metric)
            for group, values in scores.items()
            for metric in values
        }

        if keys != coverage.setdefault(run_group, keys):
            raise ValueError(f"Inconsistent score coverage for {run_group}")

        for group, values in scores.items():
            for metric, value in values.items():
                observation = {
                    "variant": run_group,
                    "seed": seed,
                    "scope": group,
                    "metric": metric,
                    "value": value,
                }
                rows.append(observation)

    for field, selection in (("scope", groups), ("metric", metrics)):
        if selection is not None and (
            not selection or set(selection) - {row[field] for row in rows}
        ):
            raise ValueError(f"Select known, nonempty {field} values")

    return [
        row
        for row in rows
        if (groups is None or row["scope"] in groups)
        and (metrics is None or row["metric"] in metrics)
    ]


def summarize(
    observations: Sequence[Mapping[str, Any]],
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    random_seed: int = 0,
) -> dict[str, Any]:
    """Compute equal-weight run means, sample SD, and percentile CIs.

    Each observation contains variant/scope/metric/seed/value. Exactly one
    finite scalar per key and seed is required, and SDs/CIs aren't computed for
    single-run groups.
    """
    if not 0 < confidence < 1 or resamples < 1:
        raise ValueError("Require 0 < confidence < 1 and positive resamples")

    groups: dict[tuple[str, str, str], dict[int, float]] = {}
    for row in observations:
        key = (row["variant"], row["scope"], row["metric"])
        seed, value = row["seed"], float(row["value"])

        if not np.isfinite(value):
            raise ValueError(f"Nonfinite observation: {key}/{seed}")

        values = groups.setdefault(key, {})
        if seed in values:
            raise ValueError(f"Duplicate observation: {key}/{seed}")

        values[seed] = value

    rng = np.random.default_rng(random_seed)
    rows = []

    for (variant, scope, metric), by_seed in sorted(groups.items()):
        seeds = sorted(by_seed)
        values = np.array([by_seed[s] for s in seeds])
        low = high = std = None

        if len(values) > 1:
            std = float(values.std(ddof=1))

            # chunk draws to avoid allocating resamples x runs all at once
            chunks = []
            for start in range(0, resamples, 256):
                size = (min(256, resamples - start), len(values))
                draws = rng.choice(values, size=size)
                chunks.append(draws.mean(1))
            means = np.concatenate(chunks)
            low, high = map(
                float,
                np.quantile(
                    means, [(1 - confidence) / 2, (1 + confidence) / 2]
                ),
            )

        summary_row = {
            "variant": variant,
            "scope": scope,
            "metric": metric,
            "seeds": seeds,
            "values": values.tolist(),
            "n_seeds": len(seeds),
            "mean": float(values.mean()),
            "std": std,
            "ci_low": low,
            "ci_high": high,
        }
        rows.append(summary_row)

    return {
        "rows": rows,
        "confidence": confidence,
        "resamples": resamples,
        "bootstrap_seed": random_seed,
    }


def paired_differences(
    summary: Mapping[str, Any],
    references: Mapping[str, str],
) -> dict[str, Any]:
    """Summarize changes between methods and a reference paired seed-wise.

    References can be suitable caller-defined values (ablations, baselines,
    etc.). Seed values are explicitly checked across the comparison pairs.
    """
    index = {
        (r["variant"], r["scope"], r["metric"]): r for r in summary["rows"]
    }
    observations = []

    for (method, scope, metric), row in index.items():
        if method not in references:
            continue

        parent = index.get((references[method], scope, metric))
        if parent is None:
            raise ValueError(
                f"Missing reference for {method}/{scope}/{metric}"
            )

        left = dict(zip(row["seeds"], row["values"], strict=True))
        right = dict(zip(parent["seeds"], parent["values"], strict=True))
        if (
            len(left) != len(row["seeds"])
            or len(right) != len(parent["seeds"])
            or left.keys() != right.keys()
        ):
            raise ValueError(
                "Paired comparisons require unique, matching seeds"
            )

        for seed, value in left.items():
            difference = {
                "variant": f"{method} minus {references[method]}",
                "scope": scope,
                "metric": metric,
                "seed": seed,
                "value": value - right[seed],
            }
            observations.append(difference)

    return summarize(
        observations,
        confidence=summary.get("confidence", 0.95),
        resamples=summary.get("resamples", 2000),
        random_seed=summary.get("bootstrap_seed", 0),
    )
