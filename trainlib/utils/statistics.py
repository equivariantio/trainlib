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
    """
    Convert (run group, seed, scores) results into statistical observations.

    Full score coverage must agree within each run group before filtering. The
    statistics/table schema calls run groups variants and data groups scopes.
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

        rows.extend(
            {
                "variant": run_group,
                "seed": seed,
                "scope": group,
                "metric": metric,
                "value": value,
            }
            for group, values in scores.items()
            for metric, value in values.items()
        )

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
    """
    Equal-weight run means, sample SD and whole-run percentile CIs.

    Each observation has variant/scope/metric/seed/value. Exactly one finite
    scalar per key and seed is required. Single-run SDs/CIs are unavailable.
    No subtask aggregation or missing-run imputation is performed.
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
            means = np.concatenate(
                [
                    rng.choice(
                        values, size=(min(256, resamples - i), len(values))
                    ).mean(1)
                    for i in range(0, resamples, 256)
                ]
            )
            low, high = map(
                float,
                np.quantile(
                    means, [(1 - confidence) / 2, (1 + confidence) / 2]
                ),
            )

        rows.append(
            {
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
        )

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
    """
    Summarize method-minus-reference changes, paired by explicit seed.

    References are caller-defined (ablations, baselines, etc.). Require
    matching coverage instead of silently comparing different run sets.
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

        observations.extend(
            {
                "variant": f"{method} minus {references[method]}",
                "scope": scope,
                "metric": metric,
                "seed": s,
                "value": v - right[s],
            }
            for s, v in left.items()
        )

    return summarize(
        observations,
        confidence=summary.get("confidence", 0.95),
        resamples=summary.get("resamples", 2000),
        random_seed=summary.get("bootstrap_seed", 0),
    )
