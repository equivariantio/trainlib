"""Textual and tabular reports from recorded observations."""

import sys
from typing import Any, TextIO
from pathlib import Path
from collections.abc import Mapping

import pandas as pd
from rich.console import Console

from trainlib.record import RecordProcessor
from trainlib.utils.tables import (
    tex_escape,
    write_summary,
    write_publication_table,
)
from trainlib.console.tables import compact_table
from trainlib.utils.artifacts import write_bytes


class Tabulator(RecordProcessor):
    """The textual/tabular counterpart to Plotter.

    This class can be used live (during training as records are being written)
    or entirely for post-processing after a run has completed. In experiment
    contexts, multi-run summaries are passed to ``write_summary`` and
    ``write_publication``, which by default pass through to the corresponding
    table utilities.

    Subclasses can override ``tables()`` to supply a different layout strategy
    (e.g., changing the reported DataFrame columns/row/labels).
    """

    def tables(
        self,
        session: str | None = None,
        *,
        epoch: int | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Produce an epoch-indexed DataFrame per group with metric columns.

        Each metric follows its channel's reduction/reporting rules.
        """
        tables = {}
        for group, metrics in self.metric_groups(session).items():
            table = pd.DataFrame(metrics).sort_index().rename_axis("epoch")

            if epoch is not None:
                table = table.loc[table.index == epoch]

            if not table.empty:
                tables[group] = table

        return tables

    def write_run(self, output: str | Path) -> None:
        """Write the standard training history and final-evaluation tables."""
        output = Path(output)
        if len(self.record_index.select(session="train")):
            self.write(output / "history.csv", session="train")

        if len(self.record_index.select(session="final")):
            for extension in ("csv", "txt", "tex"):
                self.write(output / f"final.{extension}", session="final")

    def write_summary(
        self, summary: Mapping[str, Any], output: str | Path
    ) -> None:
        """Write an aggregated experiment summary."""
        write_summary(summary, Path(output))

    @staticmethod
    def print_summary(
        summary: Mapping[str, Any], *, width: int | None = None
    ) -> None:
        """Print compact run-group means from an aggregated summary."""
        rows = pd.DataFrame(summary.get("rows", []))
        if rows.empty:
            return
        console = Console(width=width)
        for scope, frame in rows.groupby("scope", sort=False):
            table = frame.pivot(
                index="variant", columns="metric", values="mean"
            )
            table.index.name = "group"
            console.print(
                compact_table(
                    table,
                    console.width,
                    title=f"Final metrics · {scope} (means)",
                )
            )

    def write_publication(
        self, summary: Mapping[str, Any], output: str | Path, **kwargs: Any
    ) -> None:
        """Write publication tables for the provided aggregated summary."""
        write_publication_table(summary, Path(output), **kwargs)

    def text(
        self,
        session: str | None = None,
        *,
        epoch: int | None = None,
        precision: int = 4,
    ) -> str:
        """Format group tables."""
        if precision < 0:
            raise ValueError("precision must be nonnegative")

        return "\n\n".join(
            f"[{group}]\n"
            + table.to_string(float_format=lambda x: f"{x:.{precision}g}")
            for group, table in self.tables(session, epoch=epoch).items()
        )

    def print(
        self,
        session: str | None = None,
        *,
        epoch: int | None = None,
        precision: int = 4,
        file: TextIO | None = None,
        width: int | None = None,
    ) -> None:
        """Print a report to a stream (stdout by default)."""
        if precision < 0:
            raise ValueError("precision must be nonnegative")

        file = sys.stdout if file is None else file
        console = Console(file=file, width=width)

        for group, table in self.tables(session, epoch=epoch).items():
            console.print(
                compact_table(
                    table, console.width, title=str(group), precision=precision
                )
            )

    def write(
        self,
        path: str | Path,
        session: str | None = None,
        *,
        epoch: int | None = None,
        precision: int = 4,
    ) -> Path:
        """Write .txt, .csv, or booktabs .tex table fragment.

        The tabular format to use is inferred from the file extension in the
        provided path. CSV has numerical precision controlled by ``precision``
        and has headers for groups and epochs. For TeX formats, one table per
        group is written.
        """
        path = Path(path)

        if precision < 0:
            raise ValueError("precision must be nonnegative")

        if path.suffix == ".txt":
            content = self.text(session, epoch=epoch, precision=precision)
        elif path.suffix == ".csv":
            tables = self.tables(session, epoch=epoch)
            if tables:
                frame = pd.concat(tables, names=["group", "epoch"])
                content = frame.to_csv()
            else:
                content = "group,epoch\n"
        elif path.suffix == ".tex":
            lines = ["% Requires booktabs."]
            for group, table in self.tables(session, epoch=epoch).items():
                lines += [
                    r"\par\noindent\textbf{" + tex_escape(group) + "}",
                    r"\begin{tabular}{l" + "r" * len(table.columns) + "}",
                    r"\toprule",
                    " & ".join(
                        tex_escape(c)
                        for c in [table.index.name or "epoch", *table.columns]
                    )
                    + r" \\",
                    r"\midrule",
                ]

                for index, row in table.iterrows():
                    cells = [tex_escape(index)]
                    for value in row:
                        if pd.isna(value):
                            cells.append("---")
                        elif isinstance(value, (int, float)):
                            cells.append(tex_escape(f"{value:.{precision}g}"))
                        else:
                            cells.append(tex_escape(value))

                    lines.append(" & ".join(cells) + r" \\")
                lines.append(r"\bottomrule\end{tabular}")
            content = "\n".join(lines)
        else:
            raise ValueError("Report path must end in .txt, .csv or .tex")

        write_bytes(path, (content.rstrip("\n") + "\n").encode())

        return path
