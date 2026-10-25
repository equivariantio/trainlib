"""Bounded console tables and shared live run displays."""

from math import isfinite
from time import monotonic
from typing import Any
from collections import Counter
from collections.abc import Mapping, Sequence

import pandas as pd
from rich.live import Live
from rich.text import Text
from rich.table import Table
from rich.console import Group, Console


def compact_table(
    frame: Any,
    width: int,
    *,
    title: str = "",
    precision: int = 4,
    row_styles: Mapping[str, str] | None = None,
    label_styles: Mapping[str, str] | None = None,
) -> Table:
    """Fit complete numeric cells in provided width constraints."""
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
        columns.append(values)
        used += size + 2

    for i, value in enumerate(index):
        style = (row_styles or {}).get(value, "")
        table.add_row(
            Text(value, style=(label_styles or {}).get(value, "")),
            *(Text(values[i], style=style) for values in columns),
        )

    omitted = len(frame.columns) - len(columns)
    if omitted:
        table.caption = f"+ {omitted} metrics omitted"

    return table


class ConsoleDisplay:
    """Display management for live updating console outputs.

    This object is the primary construct used for controlling textual reporting
    to the console. Previously ``Reporter`` sessions worked with ``tqdm``
    progress bars and mostly wrote ``Tabulator`` text directly, piling up in
    the terminal for long runs. ``ConsoleDisplay`` centralizes management for
    this textual output and supports live updating console regions.

    Note that "plain mode" emits summaries and run transitions without the more
    involved cursor control required for live updates, recovering simpler
    terminal outputs.
    """

    def __init__(
        self,
        *,
        mode: str = "auto",
        width: int | None = None,
        enabled: bool = True,
        preview: int = 7,
        console: Console | None = None,
        final_report: bool = True,
    ) -> None:
        if mode not in {"auto", "live", "plain"}:
            raise ValueError("display must be auto, live, or plain")

        if preview < 1 or (width is not None and width < 20):
            raise ValueError("Invalid console dimensions or completion timer")

        self.console = console or Console(width=width)
        self.enabled = enabled
        self.final_report = final_report
        self.interactive = (
            enabled
            and mode != "plain"
            and (mode == "live" or self.console.is_terminal)
        )
        self.preview = preview
        self.runs = {}
        self.details = {}
        self.results = {}
        self.metric_frames = {}
        self.show_progress = True
        self.show_metrics = True
        self.epochs = {}
        self.stagnant = {}
        self.horizons = {}
        self.run_name = ""
        self.phase = ""
        self.count = 0
        self.total = None
        self.loss = None
        self.tables = {}
        self.title = ""
        self.live = None

    def __enter__(self):
        if self.interactive:
            self.live = Live(
                console=self.console,
                get_renderable=self.render,
                refresh_per_second=20,
                vertical_overflow="ellipsis",
                transient=True,
            )
            self.live.start()

        return self

    def __exit__(self, *exc):
        if self.live is not None:
            self.live.stop()
            self.live = None

        if self.enabled and self.final_report:
            if self.runs:
                counts = Counter(row[1] for row in self.runs.values())

                self.console.print(
                    Text(
                        "Experiment completed"
                        if exc[0] is None
                        else "Experiment interrupted"
                    )
                )
                self.console.print(self._counts(counts))
                self.console.print(self.group_view(final=True))

                if self.show_metrics:
                    self.console.print(self.experiment_metrics())
            elif self.interactive and self.tables:
                self.console.print(self.metric_view())

    def set_runs(self, specs: Sequence[Mapping[str, Any]]) -> None:
        self.runs = {
            s["name"]: [s.get("group", s["name"]), "queued", 0.0]
            for s in specs
        }

        for spec in specs:
            total = spec.get("max_epochs", 0)
            self.epochs[spec["name"]] = (0, total)
            self.horizons[spec["name"]] = min(
                total, spec.get("stop_after_epochs", total)
            )

    def status(self, name: str, status: str) -> None:
        self.runs[name][1:] = [status, monotonic()]
        if status == "running":
            self.run_name = name
            self.tables = {}
            self.phase = ""

        if self.enabled and not self.interactive:
            self.console.print(Text(f"{name}: {status}"))

    def start_phase(
        self, label: str, total: int | None, *, name: str = ""
    ) -> None:
        self.phase, self.total, self.count, self.loss = label, total, 0, None
        self.details[name or self.run_name or "run"] = [label, 0, total]

    def advance(self, loss: float, *, name: str = "") -> None:
        self.count += 1
        self.loss = loss
        detail = self.details.get(name or self.run_name or "run")
        if detail is not None:
            detail[1] += 1

    def summary(self, tables: Mapping[str, Any], title: str) -> None:
        if self.runs:
            return

        self.tables, self.title = dict(tables), title
        if self.enabled and not self.interactive:
            self.console.print(self.metric_view())

    def message(self, message: str) -> None:
        if self.enabled:
            self.console.print(Text(message))

    def metric_view(self):
        return Group(
            Text(self.title),
            *(
                compact_table(frame, self.console.width, title=str(name))
                for name, frame in self.tables.items()
            ),
        )

    def _run_rows(self):
        """Select the bounded experiment queue surrounding the active run."""
        active, completed, queued = [], [], []
        for name, (_, status, _) in self.runs.items():
            if status == "running":
                active.append((name, status))
            elif status == "queued":
                queued.append((name, status))
            else:
                completed.append((name, status))

        # keep active runs centrally visible
        room = max(0, self.preview - len(active))
        above = min(len(completed), room // 2)
        below = min(len(queued), room - above)
        above = min(len(completed), room - below)

        return (completed[-above:] if above else []) + active + queued[:below]

    def group_view(self, *, final: bool = False):
        """Render group summaries independently of the individual run view."""
        groups = {}
        for group, status, _ in self.runs.values():
            groups.setdefault(group, Counter())[status] += 1

        names = list(groups)
        focus = next(
            (i for i, g in enumerate(names) if groups[g]["running"]), 0
        )
        start = max(
            0, min(focus - self.preview // 2, len(names) - self.preview)
        )
        visible = names if final else names[start : start + self.preview]
        group_table = self._tracker("Groups", visible)
        for name in visible:
            self._aggregate_row(group_table, name, groups[name])

        if not final and len(names) > self.preview:
            group_table.caption = f"{len(names) - self.preview} other groups"

        return group_table

    def _tracker(self, heading: str, names: Sequence[str]) -> Table:
        """Label/bar/count layout for each tracking level.

        This method sets up the high-level layout of progress bars and counters
        shared by all labeled tracker groups in the console output (experiment,
        run groups, and runs).
        """
        table = Table(box=None, expand=False, show_header=bool(heading))
        label_width, bar_width, count_width = self._dimensions()
        table.add_column(
            heading,
            justify="left",
            no_wrap=True,
            overflow="ellipsis",
            width=label_width,
        )
        table.add_column("", width=bar_width, no_wrap=False)
        table.add_column(
            "",
            width=count_width,
            justify="left",
            no_wrap=False,
            overflow="fold",
        )

        return table

    def _dimensions(self) -> tuple[int, int, int]:
        """Share column widths across every tracker in the display."""
        names = ["Experiment", "Groups", "Runs", self.run_name]
        names.extend(self.runs)
        names.extend(row[0] for row in self.runs.values())
        counts = Counter(row[1] for row in self.runs.values())
        counters = [len(self._counts(counts).plain)]
        for name, (epoch, total) in self.epochs.items():
            counters.append(len(f"{epoch} / {self.horizons.get(name, total)}"))

        count_width = max(counters)
        if self.details:
            count_width = max(count_width, min(38, self.console.width // 2))

        available = max(3, self.console.width - count_width - 6)
        label_width = min(
            max(Text(n).cell_len for n in names), max(1, available // 2)
        )
        bar_width = min(24, max(1, available - label_width))

        return label_width, bar_width, count_width

    @staticmethod
    def _counts(counts: Counter) -> Text:
        text = f"{counts['done']} / {sum(counts.values())}"
        if counts["failed"]:
            text += f" (failed: {counts['failed']})"

        return Text(text)

    def _dots(self, states: Sequence[str]) -> Text:
        """Create layouts of dots representing the status of group elements.

        The core groups and their progress representations are:

        - Experiment; dots are run groups
        - Run groups; dots are individual runs
        - Runs; dots are session epochs
        """
        width = self._dimensions()[1]
        dots = Text()
        for i, state in enumerate(states):
            if i and i % width == 0:
                dots.append("\n")

            style = {
                "done": "green",
                "failed": "red",
                "queued": "dim",
                "running": "bold" if int(monotonic() * 6) % 2 else "dim",
            }[state]
            dots.append(".", style=style)

        return dots

    def _aggregate_row(self, table: Table, name: str, counts: Counter) -> None:
        states = [
            status for group, status, _ in self.runs.values() if group == name
        ]
        table.add_row(Text(name), self._dots(states), self._counts(counts))

    def training_progress(
        self,
        name: str,
        epoch: int,
        total: int,
        patience: int | None = None,
        stagnant: int = 0,
    ) -> None:
        """Record completed run epochs."""
        self.run_name = name or "run"
        self.epochs[self.run_name] = (epoch, total)
        self.horizons[self.run_name] = (
            min(total, epoch + max(0, patience - stagnant))
            if patience is not None
            else total
        )

        if stagnant and epoch:
            self.stagnant.setdefault(self.run_name, set()).add(epoch)

    def run_view(self) -> Group:
        """Render the shared run progress, phase details, and metric tables.

        Experiments (i.e., under the ``experiment`` subcommand) add neighboring
        queue rows for other experiment runs, while standalone training (i.e.,
        under the ``train`` subcommand) uses the same view with one row.
        """
        parts = []
        rows = (
            self._run_rows()
            if self.runs
            else ([(self.run_name, "running")] if self.run_name else [])
        )
        if rows:
            runs = self._tracker("Runs", [name for name, _ in rows])
            for name, status in rows:
                completed, total = self.epochs.get(name, (0, 0))
                horizon = self.horizons.get(name, total)
                if status in {"done", "failed"}:
                    horizon = completed

                red = self.stagnant.get(name, set())
                states = [
                    ("failed" if i in red else "done")
                    if i <= completed
                    else "running"
                    if i == completed + 1 and status == "running"
                    else "queued"
                    for i in range(1, horizon + 1)
                ]
                runs.add_row(
                    Text(name),
                    self._dots(states),
                    self._run_detail(name, completed, horizon),
                )

            if len(self.runs) > len(rows):
                runs.caption = f"{len(self.runs) - len(rows)} other runs"

            parts.append(runs)

        if not self.runs and self.tables:
            parts.extend((Text(""), self.metric_view()))

        return Group(*parts)

    def _run_detail(self, name: str, epoch: int, horizon: int) -> Text:
        text = Text(f"{epoch} / {horizon}")
        if name in self.details:
            phase, batch, total = self.details[name]
            text.append(f" · {phase} · batch {batch}")
            if total is not None:
                text.append(f"/{total}")

        return text

    def completed_scores(self, name: str, scores: Mapping[str, Any]) -> None:
        """Store a run result."""
        self.results[name] = scores
        self._prepare_metrics()

    def _prepare_metrics(self) -> None:
        """Build a replacement metric table on the result-producing thread."""
        groups = list(dict.fromkeys(row[0] for row in self.runs.values()))
        values = {}
        for name, scores in self.results.items():
            group = self.runs[name][0]
            for scope, metrics in scores.items():
                for metric, value in metrics.items():
                    if isfinite(value):
                        values.setdefault(scope, {}).setdefault(
                            metric, {}
                        ).setdefault(group, []).append(value)

        frames = {}
        for scope, metrics in values.items():
            frame = pd.DataFrame(
                {
                    metric: {
                        group: sum(samples) / len(samples)
                        for group, samples in by_group.items()
                    }
                    for metric, by_group in metrics.items()
                }
            ).reindex(groups)
            frame.index.name = "group"
            frames[scope] = frame

        self.metric_frames = frames

    def experiment_metrics(self):
        """Render cached means with completion and activity color styles."""
        groups = list(dict.fromkeys(row[0] for row in self.runs.values()))
        styles, labels = {}, {}
        for group in groups:
            names = [n for n, row in self.runs.items() if row[0] == group]
            if all(
                self.runs[n][1] == "done" and n in self.results for n in names
            ):
                styles[group] = "green"

            if any(self.runs[n][1] == "running" for n in names):
                labels[group] = "bold" if int(monotonic() * 6) % 2 else "dim"

        tables = []
        for scope, frame in self.metric_frames.items():
            tables.append(
                compact_table(
                    frame,
                    self.console.width,
                    title=f"Final metrics · {scope} (means)",
                    row_styles=styles,
                    label_styles=labels,
                )
            )

        return (
            Group(*tables)
            if tables
            else Text("Awaiting completed run metrics", style="dim")
        )

    def render(self):
        parts = []
        if self.runs and self.show_progress:
            counts = Counter(row[1] for row in self.runs.values())
            experiment = self._tracker("", ["Experiment"])
            groups = {}
            for group, status, _ in self.runs.values():
                groups.setdefault(group, []).append(status)

            states = [
                "running"
                if "running" in items
                else "queued"
                if "queued" in items
                else "failed"
                if "failed" in items
                else "done"
                for items in groups.values()
            ]
            experiment.add_row(
                Text("Experiment"),
                self._dots(states),
                self._counts(Counter(states)),
            )
            parts.extend((experiment, Text(""), self.group_view(), Text("")))

        if self.show_progress or not self.runs:
            parts.append(self.run_view())
        if self.runs and self.show_metrics:
            parts.extend((Text(""), self.experiment_metrics()))

        return Group(*parts)
