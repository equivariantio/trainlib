import os
import re
import math
import warnings
from typing import Any
from pathlib import Path
from functools import cache
from contextlib import contextmanager
from collections.abc import Mapping, Generator

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.figure import FigureBase

FILE = Path(__file__).parent.absolute()


@cache
def _register_kp_fonts() -> None:
    """Handler for package-specific KP font offerings."""
    for path in sorted((FILE / "fonts" / "kpfonts-otf").glob("*.otf")):
        font_manager.fontManager.addfont(path)


def _resolve_styles(style: list[str] | None) -> list[str]:
    default = str(FILE / "custom.mplstyle")
    if style is None:
        style = [os.environ.get("TRAINLIB_PLOT_STYLE") or default]

    resolved = [default if item == "kp" else item for item in style]
    if default in resolved:
        _register_kp_fonts()

    return resolved


def _lowercase_label(text: Text) -> str:
    label = text.get_text()

    # preserve Mathtext commands and variable case
    parts = re.split(r"(?<!\\)\$", label) if text.get_parse_math() else [label]
    if len(parts) % 2 == 0:
        return label.lower()

    parts[::2] = [part.lower() for part in parts[::2]]
    return "$".join(parts)


def _small_caps(text: Text | None, *, lowercase: bool = False) -> None:
    if text is None or not text.get_text() or text.get_usetex():
        return

    if lowercase:
        text.set_text(_lowercase_label(text))
    if text.get_fontfeatures() is None:
        text.set_fontfeatures(["smcp"])


def _style_figure_labels(figure: FigureBase) -> None:
    _small_caps(figure._suptitle)
    _small_caps(figure._supxlabel, lowercase=True)
    _small_caps(figure._supylabel, lowercase=True)
    for subfigure in figure.subfigs:
        _style_figure_labels(subfigure)


def _style_headings(figure: plt.Figure) -> None:
    family = plt.rcParams["font.family"]
    sans = plt.rcParams["font.sans-serif"]
    if family != ["sans-serif"] or sans[:1] != ["KpSans"]:
        return

    _style_figure_labels(figure)
    for axes in figure.axes:
        for title in (axes.title, axes._left_title, axes._right_title):
            _small_caps(title)
        for axis in axes._axis_map.values():
            _small_caps(axis.label, lowercase=True)


def save_figure(figure: plt.Figure, path: str | Path) -> None:
    """Save an MPL figure and close gracefully on failure.

    With the bundled style, apply the heading typography before export.
    This helper additionally tries to grow cramped constrained layouts before
    retrying the export if there are issues (this has been a recurring export
    problem).
    """
    try:
        _style_headings(figure)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # match MPL's warning text, which controls the retry path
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
) -> Generator[None]:
    """Temporarily apply ordered styles with keyword overrides applied last.

    The bundled KP style is used when no style is specified.
    """
    with plt.style.context([*_resolve_styles(style), kwargs]):
        yield


def set_style(
    style: list[str] | None = None,
    **kwargs: str,
) -> None:
    plt.style.use([*_resolve_styles(style), kwargs])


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
