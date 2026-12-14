"""JSON, CSV and publication TeX export tools for run summaries."""

import json
from math import lcm, isclose
from typing import Any, Literal
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

type Direction = Literal["min", "max", "absolute"]
type Column = tuple[str, str]
type RowKey = tuple[str, str, str]
type SummaryRow = Mapping[str, Any]


@dataclass(frozen=True)
class _TableData:
    methods: list[str]
    scopes: list[str]
    columns: list[Column]
    index: dict[RowKey, SummaryRow]


@dataclass(frozen=True)
class _Panel:
    scopes: list[str]
    columns: list[Column]
    spans: list[int]


def tex_escape(value: object) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }

    return "".join(replacements.get(c, c) for c in str(value))


def _number(value: float | None) -> str:
    return "---" if value is None else f"{value:.5g}"


def _tex_row(cells: Sequence[str]) -> str:
    return " & ".join(cells) + r" \\"


def _write_lines(path: Path, lines: Sequence[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


def _select_values(
    rows: Sequence[SummaryRow],
    requested: Sequence[str] | None,
    key: str,
) -> list[str]:
    available = list(dict.fromkeys(row[key] for row in rows))
    selected = (
        available if requested is None else list(dict.fromkeys(requested))
    )
    unknown = set(selected) - set(available)

    if unknown:
        raise ValueError(f"Unknown {key}: {unknown}")

    return selected


def _score(value: float, direction: Direction) -> float:
    if direction == "absolute":
        return abs(value)
    return -value if direction == "max" else value


def _cell(text: str, span: int, unit_width: float) -> str:
    """Expand a metric cell to its share of the common folded-table grid."""
    length = (
        rf"\dimexpr {unit_width * span:g}em+{2 * (span - 1)}\tabcolsep\relax"
    )

    return (
        r"\multicolumn{"
        + str(span)
        + r"}{>{\centering\arraybackslash}p{"
        + length
        + "}}{"
        + text
        + "}"
    )


def write_summary(summary: Mapping[str, Any], output: str | Path) -> None:
    """Write an experiment summary as JSON, CSV, and a TeX table.

    JSON and CSV preserve numeric precision, and JSON includes all summary
    metadata. The TeX table uses five significant digits for the mean, SD, and
    confidence bounds. Summaries for single seed trials use ``None`` for SD and
    CI bounds.
    """
    rows = summary["rows"]
    table = _render_longtable(rows)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )

    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)
    _write_lines(output / "summary.tex", table)


def _render_longtable(rows: Sequence[SummaryRow]) -> list[str]:
    lines = [
        r"\documentclass{article}",
        r"\usepackage{booktabs,longtable}",
        r"\begin{document}",
        r"\begin{longtable}{lllrrrr}",
        r"\toprule Method & Scope & Metric & $n$ & Mean & SD & CI \\",
        r"\midrule\endhead",
    ]

    for row in rows:
        ci_low, ci_high = row["ci_low"], row["ci_high"]
        interval = (
            "---"
            if ci_low is None or ci_high is None
            else f"[{_number(ci_low)}, {_number(ci_high)}]"
        )
        cells = [tex_escape(row[k]) for k in ("variant", "scope", "metric")]
        cells += [
            str(row["n_seeds"]),
            _number(row["mean"]),
            _number(row["std"]),
            interval,
        ]
        lines.append(_tex_row(cells))

    lines += [r"\bottomrule\end{longtable}", r"\end{document}"]

    return lines


def _prepare_table(
    rows: Sequence[SummaryRow],
    methods: Sequence[str] | None,
    scopes: Sequence[str] | None,
    metrics: Sequence[str] | None,
    exclude_metrics: Sequence[str],
) -> _TableData:
    """Prepare a provided sequence of rows for table representation.

    In short, this function selects ordered dimensions, rejects duplicates, and
    omits empty columns.
    """
    selected_methods = _select_values(rows, methods, "variant")
    selected_scopes = _select_values(rows, scopes, "scope")
    selected_metrics = [
        metric
        for metric in _select_values(rows, metrics, "metric")
        if metric not in exclude_metrics
        and metric.split("[", 1)[0] not in exclude_metrics
    ]

    index = {}
    for row in rows:
        key = (row["variant"], row["scope"], row["metric"])
        if key in index:
            raise ValueError(f"Duplicate summary row: {key}")
        index[key] = row

    columns = []
    for scope in selected_scopes:
        for metric in selected_metrics:
            has_scores = any(
                (method, scope, metric) in index for method in selected_methods
            )
            if has_scores:
                columns.append((scope, metric))

    if not selected_methods or not columns:
        raise ValueError("No selected table cells")

    populated_scopes = {scope for scope, _ in columns}

    return _TableData(
        selected_methods,
        [scope for scope in selected_scopes if scope in populated_scopes],
        columns,
        index,
    )


def _layout_panels(
    data: _TableData, fold_table: bool
) -> tuple[int, list[_Panel]]:
    """Use a common grid so unequal folded panels occupy the same width."""
    scopes, columns = data.scopes, data.columns
    midpoint = (len(scopes) + 1) // 2
    panels = (
        [scopes[:midpoint], scopes[midpoint:]]
        if fold_table and len(scopes) > 1
        else [scopes]
    )

    panel_columns = [[c for c in columns if c[0] in panel] for panel in panels]
    counts = [len(c) for c in panel_columns]
    width = lcm(*counts)

    # avoid an excessive TeX grid; rounded edges distribute any remainder
    if width > 120:
        width = max(counts)

    result = []
    for panel_scopes, shown in zip(panels, panel_columns, strict=True):
        edges = [round(i * width / len(shown)) for i in range(len(shown) + 1)]
        spans = [
            right - left for left, right in zip(edges, edges[1:], strict=False)
        ]
        result.append(_Panel(panel_scopes, shown, spans))

    return width, result


def _column_ranks(
    data: _TableData,
    directions: Mapping[str, Direction],
) -> dict[RowKey, int]:
    """Rank scores."""
    ranks = {}
    for scope, metric in data.columns:
        direction = directions.get(metric, "min")
        scores = {}

        for method in data.methods:
            row = data.index.get((method, scope, metric))
            if row is not None and np.isfinite(row["mean"]):
                scores[method] = _score(row["mean"], direction)

        distinct = []
        for value in sorted(scores.values()):
            if not distinct or not isclose(
                value, distinct[-1], rel_tol=1e-9, abs_tol=1e-12
            ):
                distinct.append(value)

        for method, value in scores.items():
            for position, best in enumerate(distinct[:2]):
                if isclose(value, best, rel_tol=1e-9, abs_tol=1e-12):
                    ranks[method, scope, metric] = position
                    break

    return ranks


def _format_estimate(
    row: SummaryRow | None,
    precision: int,
    deviation: bool,
    position: int | None,
) -> str:
    if row is None or not np.isfinite(row["mean"]):
        return "---"

    mean = f"{row['mean']:.{precision}f}"
    if float(mean) == 0:
        mean = f"{0:.{precision}f}"

    if position is not None:
        command = (r"\mathbf", r"\underline")[position]
        mean = command + "{" + mean + "}"

    sd = row.get("std")
    if deviation:
        spread = r"\text{---}" if sd is None else rf"\pm {sd:.{precision}f}"
        text = r"\shortstack{$" + mean + r"$\\$" + spread + "$}"
    else:
        text = "$" + mean + "$"

    return text


def _panel_header(
    panel: _Panel,
    scope_labels: Mapping[str, str],
    metric_labels: Mapping[str, str],
    unit_width: float,
) -> list[str]:
    header, rules = ["Method"], []
    column_spans = list(zip(panel.columns, panel.spans, strict=False))
    start = 2  # The first TeX column holds method names.
    for scope in panel.scopes:
        count = sum(
            span
            for (column_scope, _), span in column_spans
            if column_scope == scope
        )
        label = tex_escape(scope_labels.get(scope, scope))
        header.append(rf"\multicolumn{{{count}}}{{c}}{{{label}}}")
        rules.append(rf"\cmidrule(lr){{{start}-{start + count - 1}}}")
        start += count

    metrics = [
        _cell(tex_escape(metric_labels.get(metric, metric)), span, unit_width)
        for (_, metric), span in column_spans
    ]

    return [
        _tex_row(header),
        " ".join(rules),
        _tex_row(["", *metrics]),
        r"\midrule",
    ]


def _table_note(deviation: bool, rank: bool) -> str:
    text = (
        "Mean and sample SD across runs. "
        if deviation
        else "Mean across runs. "
    )

    if rank:
        text += (
            "Bold/underline indicate best/second unrounded scores "
            "among methods with ranks shared on ties."
        )

    text += "Dashes indicate missing entries."

    return r"\par\noindent{\footnotesize " + tex_escape(text) + "}"


def _render_publication(
    data: _TableData,
    width: int,
    panels: Sequence[_Panel],
    ranks: Mapping[RowKey, int],
    *,
    precision: int,
    deviation: bool,
    rank: bool,
    method_labels: Mapping[str, str],
    scope_labels: Mapping[str, str],
    metric_labels: Mapping[str, str],
) -> list[str]:
    # the common grid can contain many artificial columns for folding; we
    # normalize its unit width so it doesn't inflate the table sizing
    metric_columns = max(len(panel.columns) for panel in panels)
    unit_width = max(5.0, precision + 3.0) * metric_columns / width
    lines = [
        r"% Requires booktabs, array, graphicx, amsmath, adjustbox.",
        r"\begingroup\small\setlength{\tabcolsep}{4pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{@{}l"
        + (r">{\centering\arraybackslash}p{" + f"{unit_width:g}em" + "}")
        * width
        + "@{}}",
        r"\toprule\toprule",
    ]

    for panel_index, panel in enumerate(panels):
        if panel_index:
            lines.append(r"\midrule\addlinespace")

        lines.extend(
            _panel_header(panel, scope_labels, metric_labels, unit_width)
        )
        for method in data.methods:
            cells = [tex_escape(method_labels.get(method, method))]
            column_spans = zip(panel.columns, panel.spans, strict=True)
            for (scope, metric), span in column_spans:
                key = (method, scope, metric)
                text = _format_estimate(
                    data.index.get(key),
                    precision,
                    deviation,
                    ranks.get(key),
                )
                cells.append(_cell(text, span, unit_width))

            lines.append(_tex_row(cells))

    return lines + [
        r"\bottomrule\bottomrule\end{tabular}\end{adjustbox}\endgroup",
        _table_note(deviation, rank),
    ]


def _standalone_wrapper(table_name: str) -> list[str]:
    return [
        r"\documentclass[10pt]{article}",
        r"\usepackage[margin=12mm,landscape]{geometry}",
        r"\usepackage{booktabs,array,graphicx,amsmath,adjustbox}",
        r"\begin{document}",
        r"\input{" + table_name + "}",
        r"\end{document}",
    ]


def write_publication_table(
    summary: Mapping[str, Any],
    output: str | Path,
    *,
    methods: Sequence[str] | None = None,
    scopes: Sequence[str] | None = None,
    metrics: Sequence[str] | None = None,
    exclude_metrics: Sequence[str] = (),
    method_labels: Mapping[str, str] | None = None,
    scope_labels: Mapping[str, str] | None = None,
    metric_labels: Mapping[str, str] | None = None,
    directions: Mapping[str, Direction] | None = None,
    decimals: int = 2,
    fold_table: bool = False,
    rank: bool = True,
    stem: str = "summary_publication",
) -> list[Path]:
    """Write mean/SD tables and standalone TeX document wrappers.

    Functional details of the table style:

    - Grouped scope headers contain subcolumns by metric.
    - With ``fold_table=True``, two panels are used for the single table with
      columns being broken over two rows. The shorter (second) panel will be
      expanded to match with the width of the whole table.
    - Best and second best distinct, unrounded scores are bold and underlined,
      respectively.
    """
    if not 0 <= decimals <= 6:
        raise ValueError("decimals must be between zero and six")

    valid_filename_chars = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
    )
    if not stem or any(c not in valid_filename_chars for c in stem):
        raise ValueError(
            "stem must be a simple filename using letters, digits, '_' or '-'"
        )

    directions = directions or {}
    if any(d not in {"min", "max", "absolute"} for d in directions.values()):
        raise ValueError("Metric directions must be min, max or absolute")

    data = _prepare_table(
        summary["rows"], methods, scopes, metrics, exclude_metrics
    )
    width, panels = _layout_panels(data, fold_table)
    ranks = _column_ranks(data, directions) if rank else {}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    paths = []
    for deviation in (False, True):
        lines = _render_publication(
            data,
            width,
            panels,
            ranks,
            precision=decimals if deviation else decimals + 1,
            deviation=deviation,
            rank=rank,
            method_labels=method_labels or {},
            scope_labels=scope_labels or {},
            metric_labels=metric_labels or {},
        )

        name = stem + ("_sd" if deviation else "")
        table = output / (name + "_table.tex")
        wrapper = output / (name + ".tex")

        _write_lines(table, lines)
        _write_lines(wrapper, _standalone_wrapper(table.name))

        paths.extend([table, wrapper])

    return paths
