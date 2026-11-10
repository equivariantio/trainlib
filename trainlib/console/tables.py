"""Compact metric tables shared by console views and tabulators."""

from math import isfinite
from typing import Any
from collections.abc import Mapping

from rich.text import Text
from rich.table import Table


def compact_table(
    frame: Any,
    width: int,
    *,
    title: str = "",
    precision: int = 4,
    row_styles: Mapping[str, str] | None = None,
    label_styles: Mapping[str, str] | None = None,
) -> Table:
    """Fit decimal-aligned numeric cells in provided width constraints."""
    table = Table(title=title, box=None, padding=(0, 1), expand=False)
    index = [str(value) for value in frame.index]
    first = min(12, max([len(frame.index.name or "epoch"), *map(len, index)]))
    table.add_column(frame.index.name or "epoch", width=first, no_wrap=True)
    used = first + 2
    columns = []
    labels = set()
    for column in frame.columns:
        values = [
            f"{v:.{precision}g}" if isinstance(v, (int, float)) else str(v)
            for v in frame[column]
        ]
        numeric = [
            i
            for i, value in enumerate(frame[column])
            if isinstance(value, (int, float)) and isfinite(value)
        ]
        parts = {i: values[i].partition(".") for i in numeric}
        if any(point for _, point, _ in parts.values()):
            left = max(len(whole) for whole, _, _ in parts.values())
            right = max(len(fraction) for _, _, fraction in parts.values())
            for i, (whole, point, fraction) in parts.items():
                values[i] = (
                    whole.rjust(left) + (point or " ") + fraction.ljust(right)
                )
        size = max(8, max(map(len, values), default=0))
        size = max(size, min(18, len(str(column))))

        if used + size + 2 > width:
            break
        label = str(column)
        if len(label) > size:
            label = label[: size - 1] + "…"

        original = label
        suffix = 2
        while label in labels:
            ending = f"~{suffix}"
            label = original[: size - len(ending)] + ending
            suffix += 1

        labels.add(label)
        table.add_column(label, width=size, justify="right", no_wrap=True)
        # Pre-align cells: Rich's right justification strips trailing spaces.
        columns.append([value.rjust(size) for value in values])
        used += size + 2

    for i, value in enumerate(index):
        style = (row_styles or {}).get(value, "")
        table.add_row(
            Text(value, style=(label_styles or {}).get(value, "")),
            *(
                Text(values[i], style=style, justify="left")
                for values in columns
            ),
        )

    omitted = len(frame.columns) - len(columns)
    if omitted:
        table.caption = f"+ {omitted} metrics omitted"

    return table
