"""Trainlib plotting options and run summary figures."""

import os
import math
from typing import Any
from pathlib import Path
from contextlib import contextmanager
from collections.abc import Mapping, Generator

import matplotlib.pyplot as plt
from domainlib.plotting import set_style as _set_style
from domainlib.plotting import use_style as _use_style
from domainlib.plotting import save_figure as save_figure


def _configured_style(style: list[str] | None) -> list[str] | None:
    configured = os.environ.get("TRAINLIB_PLOT_STYLE")
    return [configured] if style is None and configured else style


@contextmanager
def use_style(
    style: list[str] | None = None,
    **kwargs: Any,
) -> Generator[None]:
    """Temporarily apply ordered styles with keyword overrides applied last.

    The bundled KP style is used when no style is specified.
    """
    with _use_style(_configured_style(style), **kwargs):
        yield


def set_style(
    style: list[str] | None = None,
    **kwargs: str,
) -> None:
    _set_style(_configured_style(style), **kwargs)


def plot_run_summary(
    summary: Mapping[str, Any],
    path: str | Path,
    *,
    method_labels: Mapping[str, str] | None = None,
) -> None:
    """Produce and save a run summary plot.

    This plot attempts to layout one panel per scope/metric, with support for
    run means and bootstrap CIs.
    """
    rows = summary["rows"]
    panels = list(dict.fromkeys((r["scope"], r["metric"]) for r in rows))
    if not panels:
        raise ValueError("No summary panels")

    methods = list(dict.fromkeys(r["variant"] for r in rows))
    columns = min(3, len(panels))
    height = max(2.6, 0.3 * len(methods) + 1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with use_style():
        fig, axes = plt.subplots(
            math.ceil(len(panels) / columns),
            columns,
            squeeze=False,
            figsize=(5 * columns, height * math.ceil(len(panels) / columns)),
            layout="constrained",
        )

        try:
            for ax, (scope, metric) in zip(axes.flat, panels, strict=False):
                shown = [
                    r
                    for r in rows
                    if (r["scope"], r["metric"]) == (scope, metric)
                ]

                for row in shown:
                    y = methods.index(row["variant"])

                    if row.get("ci_low") is not None:
                        ax.plot(
                            [row["ci_low"], row["ci_high"]], [y, y], color="C0"
                        )

                    ax.plot(row["mean"], y, "o", color="C0")

                labels = method_labels or {}
                ax.set_yticks(
                    range(len(methods)), [labels.get(m, m) for m in methods]
                )
                ax.invert_yaxis()
                ax.set_title(f"{scope} · {metric}")
                ax.set_xlabel("Mean (confidence interval when available)")
                ax.grid(axis="x", alpha=0.2)

            for ax in list(axes.flat)[len(panels) :]:
                ax.set_visible(False)

            save_figure(fig, path)
        finally:
            plt.close(fig)
