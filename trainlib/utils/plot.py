import math
from typing import Any
from pathlib import Path
from collections.abc import Mapping

import matplotlib as mpl
import matplotlib.pyplot as plt

FILE = Path(__file__).parent.absolute()


class use_style:
    def __init__(
        self,
        style: list[str] | None = None,
        **kwargs: str,
    ) -> None:
        super().__init__()

        if style is None:
            style = [str(Path(FILE, "custom.mplstyle"))]
        self.style = style + [kwargs]
        self.previous_style = {}

    def __enter__(self) -> None:
        self.previous_style = mpl.rcParams.copy()
        if self.style is not None:
            plt.style.use(self.style)

    def __exit__(self, *args: str, **kwargs: str) -> None:
        mpl.rcParams.update(self.previous_style)


def set_style(
    style: list[str] | None = None,
    **kwargs: str,
) -> None:
    if style is None:
        style = [str(Path(FILE, "custom.mplstyle"))]

    plt.style.use(style + [kwargs])


def plot_run_summary(summary: Mapping[str, Any], path: str | Path) -> None:
    """One panel per scope/metric, showing run means and bootstrap CIs.

    No normalization or cross-metric ranking is implied. Missing intervals
    (e.g. one run) are shown as points. Intervals are drawn by their endpoints,
    since a bootstrap percentile interval need not contain the observed mean.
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
            for ax, (scope, metric) in zip(axes.flat, panels, strict=True):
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

                ax.set_yticks(range(len(methods)), methods)
                ax.invert_yaxis()
                ax.set_title(f"{scope} · {metric}")
                ax.set_xlabel("Mean (confidence interval when available)")
                ax.grid(axis="x", alpha=0.2)

            for ax in list(axes.flat)[len(panels) :]:
                ax.set_visible(False)

            fig.savefig(path, bbox_inches="tight")
        finally:
            plt.close(fig)
