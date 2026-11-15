import math
import warnings
from typing import Any
from pathlib import Path
from contextlib import contextmanager
from collections.abc import Mapping, Iterator

import matplotlib.pyplot as plt

FILE = Path(__file__).parent.absolute()


def save_figure(figure: plt.Figure, path: str | Path) -> None:
    """Save an MPL figure and close gracefully on failure.

    This helper additionally tries to grow cramped constrained layouts before
    retrying the export if there are issues (this has been a recurring export
    problem).
    """
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Match Matplotlib's warning text, which controls the retry path.
        collapsed = (
            "constrained_layout not applied because axes sizes collapsed "
            "to zero"
        )

        for _ in range(3):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "error", message=collapsed, category=UserWarning
                    )
                    figure.savefig(path, bbox_inches="tight")
                return
            except UserWarning as warning:
                if not str(warning).startswith(collapsed):
                    raise
                figure.set_size_inches(figure.get_size_inches() * 2)

        # preserve MPL's warning if the larger canvas still can't fit
        figure.savefig(path, bbox_inches="tight")
    finally:
        plt.close(figure)


@contextmanager
def use_style(
    style: list[str] | None = None,
    **kwargs: Any,
) -> Iterator[None]:
    """Temporarily apply ordered styles with keyword overrides applied last."""
    if style is None:
        style = [str(FILE / "custom.mplstyle")]

    with plt.style.context([*style, kwargs]):
        yield


def set_style(
    style: list[str] | None = None,
    **kwargs: str,
) -> None:
    if style is None:
        style = [str(Path(FILE, "custom.mplstyle"))]

    plt.style.use(style + [kwargs])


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

    # use the package style when present
    style = FILE / "custom.mplstyle"
    with plt.style.context(str(style) if style.exists() else "default"):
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
