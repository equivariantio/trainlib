"""Training-specific state and views for console outputs."""

from copy import deepcopy
from math import isfinite
from time import time, monotonic
from typing import Any
from collections import Counter
from collections.abc import Mapping, Sequence

import pandas as pd
from rich.text import Text
from rich.table import Table
from rich.console import Group, Console
from domainlib.console.view import ConsoleView
from domainlib.console.layout import dots, timer, queue_block, preview_rows

from trainlib.console.output import RunProgress
from trainlib.console.tables import compact_table


class TrainingView(ConsoleView):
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
        refresh_per_second: float = 10,
    ) -> None:
        if mode not in {"auto", "live", "inline", "plain"}:
            raise ValueError("display must be auto, live, inline, or plain")

        if preview < 1 or (width is not None and width < 20):
            raise ValueError("Invalid console dimensions or completion timer")

        if not isfinite(refresh_per_second) or refresh_per_second <= 0:
            raise ValueError("refresh_per_second must be finite and positive")

        self.console = console or Console(width=width)
        self.refresh_per_second = refresh_per_second
        self._blink_frames = max(1, round(refresh_per_second * 0.6))
        self.enabled = enabled
        self.final_report = final_report
        self.interactive = (
            enabled
            and mode != "plain"
            and (mode in {"live", "inline"} or self.console.is_terminal)
        )
        self.preview: int = preview
        self.runs: dict[str, tuple[str, str, float]] = {}
        self.started = {}
        self.elapsed = {}
        self.windows = {}
        self.restored = set()
        self.session_started = monotonic()
        self.session_elapsed = None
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
        self._animation_frame = 0

        self._tables_version = 0
        self._results_version = 0
        self._table_data = {}

    def finish(self):
        """Freeze producer-owned elapsed times at session completion."""
        self.session_elapsed = monotonic() - self.session_started
        for name in list(self.started):
            self.elapsed[name] = monotonic() - self.started.pop(name)
            self.windows[name] = (self.windows[name][0], time())

    def report(self, interrupted=False):
        if self.enabled and self.final_report:
            if self.runs:
                counts = Counter(row[1] for row in self.runs.values())

                self.console.print(
                    Text(
                        "Experiment completed"
                        if not interrupted
                        else "Experiment interrupted"
                    )
                )
                self.console.print(
                    Group(
                        self._counts(counts),
                        self._timer(self.session_elapsed, False),
                    )
                )
                self.console.print(self.group_view(final=True))

                if self.show_metrics:
                    self.console.print(self.experiment_metrics(final=True))
            elif self.interactive and self.tables:
                self.console.print(self.metric_view())

    def set_runs(self, specs: Sequence[Mapping[str, Any]]) -> None:
        self.runs = {
            s["name"]: (s.get("variant", s["name"]), "queued", 0.0)
            for s in specs
        }

        for spec in specs:
            total = spec.get("max_epochs", 0)
            self.epochs[spec["name"]] = (0, total)
            self.horizons[spec["name"]] = min(
                total, spec.get("stop_after_epochs", total)
            )

        self._changed(force=True)

    def status(self, name: str, status: str) -> None:
        now = monotonic()
        self.runs[name] = (self.runs[name][0], status, now)
        if status == "running":
            if name not in self.started:
                self.started[name] = now
                self.windows[name] = (time(), None)
        elif name in self.started:
            self.elapsed[name] = now - self.started.pop(name)
            self.windows[name] = (self.windows[name][0], time())
        elif (
            status in {"done", "failed", "interrupted"}
            and name not in self.restored
        ):
            self.windows.setdefault(name, (time(), time()))

        if status == "running":
            self.run_name = name
            self.tables = {}
            self._table_data = {}
            self._tables_version += 1
            self.phase = ""

        if self.enabled and not self.interactive:
            self.console.print(Text(f"{name}: {status}"))

        self._changed(force=True)

    def restore_run(
        self,
        name: str,
        epochs: int,
        seconds: float | None,
        *,
        window: tuple[float, float] | None = None,
    ) -> None:
        """Restore a completed run attempt."""
        self.epochs[name] = (epochs, epochs)
        self.horizons[name] = epochs
        self.elapsed[name] = seconds
        self.windows[name] = window
        self.restored.add(name)
        self.status(name, "done")

    def run_seconds(self, name: str) -> float | None:
        started = self.started.get(name)
        if started is not None:
            return monotonic() - started
        return self.elapsed.get(name)

    def run_window(self, name: str) -> tuple[float, float] | None:
        """Return a wall-clock interval for recording and group aggregation."""
        window = self.windows.get(name)
        if window is None:
            return None
        start, end = window
        return start, time() if end is None else end

    def apply_progress(self, name: str, progress: RunProgress) -> None:
        """Merge one worker's absolute progress into its run row."""
        self.epochs[name] = (progress.epoch, progress.max_epochs)
        self.horizons[name] = progress.horizon
        self.stagnant[name] = progress.stagnant.copy()
        self.details[name] = [progress.phase, progress.count, progress.total]
        self._changed(force=False)

    @staticmethod
    def _timer(seconds: float | None, active: bool) -> Text:
        return timer(seconds, active)

    def start_phase(
        self, label: str, total: int | None, *, name: str = ""
    ) -> None:
        if not self.runs:
            run_name = name or self.run_name or "run"
            self.started.setdefault(run_name, monotonic())
            self.windows.setdefault(run_name, (time(), None))
        self.phase, self.total, self.count, self.loss = label, total, 0, None
        self.details[name or self.run_name or "run"] = [label, 0, total]

        self._changed(force=True)

    def advance(self, loss: float | None = None, *, name: str = "") -> None:
        self.count += 1
        self.loss = loss
        detail = self.details.get(name or self.run_name or "run")
        if detail is not None:
            detail[1] += 1

        self._changed(force=False)

    def summary(self, tables: Mapping[str, Any], title: str) -> None:
        if self.runs:
            return

        self.tables, self.title = dict(tables), title
        self._table_data = self._encode_tables()
        self._tables_version += 1
        self._changed(force=True)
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
        return self._preview_rows(
            [(name, row[1]) for name, row in self.runs.items()]
        )

    def _preview_rows(
        self, rows: Sequence[tuple[str, str]]
    ) -> list[tuple[str, str]]:
        """Center active items and borrow spare slots from either side."""
        completed = {}
        for name, (group, status, changed) in self.runs.items():
            if status in {"done", "failed", "interrupted"}:
                window = self.windows.get(name)
                end = window[1] if window is not None else 0.0
                finished = (end, changed)
                completed[name] = finished
                completed[group] = max(completed.get(group, (0, 0)), finished)
        return preview_rows(rows, self.preview, completed_order=completed)

    def _group_rows(self) -> list[tuple[str, str]]:
        """Share group ordering and statuses across progress and metrics."""
        groups = {}
        for group, status, _ in self.runs.values():
            groups.setdefault(group, set()).add(status)

        return [
            (name, self._group_status(states))
            for name, states in groups.items()
        ]

    @staticmethod
    def _group_status(states: set[str]) -> str:
        for status in ("running", "queued", "failed", "interrupted"):
            if status in states:
                return status
        return "done"

    def group_view(self, *, final: bool = False):
        """Render group summaries."""
        rows = self._group_rows()
        visible = [
            name for name, _ in (rows if final else self._preview_rows(rows))
        ]

        group_table = self._tracker("Groups", visible)
        for name in visible:
            self._aggregate_row(group_table, name)

        return self._preview_block(group_table, rows, visible, "groups")

    def _preview_block(self, table, rows, visible, noun: str) -> Group:
        """Place omitted completed items above and pending items below."""
        return queue_block(self.console, table, rows, visible, noun)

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

        table.add_column("", width=9, justify="right", no_wrap=True)
        return table

    def _dimensions(self) -> tuple[int, int, int]:
        """Share column widths across trackers in the console display."""
        names = ["Experiment", "Groups", "Runs", self.run_name]
        names.extend(self.runs)
        names.extend(row[0] for row in self.runs.values())
        counts = Counter(row[1] for row in self.runs.values())
        counters = [len(self._counts(counts).plain)]
        for name, (epoch, total) in self.epochs.items():
            label = f"{epoch} / {self.horizons.get(name, total)}"
            if name in self.restored:
                label += " (completed)"
            counters.append(len(label))

        count_width = max(counters)
        if self.details:
            count_width = max(count_width, min(38, self.console.width // 2))

        available = max(3, self.console.width - count_width - 17)
        label_width = min(
            max(Text(n).cell_len for n in names), max(1, available // 2)
        )
        bar_width = min(24, max(1, available - label_width))

        return label_width, bar_width, count_width

    @staticmethod
    def _counts(counts: Counter) -> Text:
        text = f"{counts['done']} / {sum(counts.values())}"
        failures = counts["failed"] + counts["interrupted"]
        if failures:
            text += f" (failed: {failures})"

        return Text(text)

    def _active_style(self) -> str:
        """Shared blink across active items in rendered console frames."""
        return "bold" if self._animation_frame >= self._blink_frames else "dim"

    def _dots(self, states: Sequence[str]) -> Text:
        """Create layouts of dots representing the status of group elements.

        The core groups and their progress representations are:

        - Experiment; dots are run groups
        - Run groups; dots are individual runs
        - Runs; dots are session epochs
        """
        return dots(states, self._dimensions()[1], self._active_style())

    def _aggregate_row(self, table: Table, name: str) -> None:
        states = [
            status for group, status, _ in self.runs.values() if group == name
        ]
        counts = Counter(states)
        members = [n for n, row in self.runs.items() if row[0] == name]
        seconds = self._group_seconds(members)
        table.add_row(
            Text(name),
            self._dots(states),
            self._counts(counts),
            self._timer(seconds, bool(counts["running"])),
            style="dim italic"
            if not counts["running"] and not counts["queued"]
            else None,
        )

    def _group_seconds(self, members: Sequence[str]) -> float | None:
        """Measure active wall time by merging overlapping run intervals."""
        unknown = (
            name in self.restored and self.windows.get(name) is None
            for name in members
        )
        if any(unknown):
            return None

        windows = [self.run_window(n) for n in members]
        intervals = sorted(window for window in windows if window is not None)
        if not intervals:
            return None

        seconds = 0.0
        start, end = intervals[0]
        for left, right in intervals[1:]:
            if left > end:
                seconds += end - start
                start = left
            end = max(end, right)

        return seconds + end - start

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

        self._changed(force=True)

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
                if status in {"done", "failed", "interrupted"}:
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
                    self._timer(self.run_seconds(name), status == "running"),
                    style="dim italic"
                    if status in {"done", "failed", "interrupted"}
                    else None,
                )

            parts.append(
                self._preview_block(
                    runs,
                    [(name, row[1]) for name, row in self.runs.items()],
                    {name for name, _ in rows},
                    "runs",
                )
            )

        if not self.runs and self.tables:
            parts.extend((Text(""), self.metric_view()))

        return Group(*parts)

    def _run_detail(self, name: str, epoch: int, horizon: int) -> Text:
        text = Text(f"{epoch} / {horizon}")
        if name in self.restored:
            text.append(" (completed)")
            text.stylize("dim")
            return text

        if name in self.details:
            phase, batch, total = self.details[name]
            text.append(f" · {phase} · batch {batch}")
            if total is not None:
                text.append(f"/{total}")

        return text

    def completed_scores(self, name: str, scores: Mapping[str, Any]) -> None:
        """Store a run result."""
        self.results[name] = deepcopy(scores)
        self._results_version += 1
        self._prepare_metrics()

        self._changed(force=True)

    def _prepare_metrics(self) -> None:
        """Build cached metric tables when completed-run scores change."""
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

    def experiment_metrics(self, *, final: bool = False) -> Group | Text:
        """Render cached means with completion and activity color styles."""
        rows = self._group_rows()
        selected = rows if final else self._preview_rows(rows)
        groups = [name for name, _ in selected]
        styles, labels = {}, {}
        for group in groups:
            names = [n for n, row in self.runs.items() if row[0] == group]
            if all(
                self.runs[n][1] == "done" and n in self.results for n in names
            ):
                styles[group] = "green"

            if any(self.runs[n][1] == "running" for n in names):
                labels[group] = self._active_style()

        tables = []
        for scope, frame in self.metric_frames.items():
            table = compact_table(
                frame.reindex(groups),
                self.console.width,
                row_styles=styles,
                label_styles=labels,
            )
            heading = Text(
                f"Final metrics · {scope} (means)",
                style="table.title",
                justify="center",
            )
            tables.append(
                queue_block(
                    self.console,
                    table,
                    rows,
                    groups,
                    "groups",
                    heading=heading,
                )
            )

        return (
            Group(*tables)
            if tables
            else Text("Awaiting completed run metrics", style="dim")
        )

    def render(self) -> Group:
        """Render console output region.

        Note: rich waits after rendering each frame, so an independent
        wall-clock blink schedule drifts against that refresh and can skip
        periodically
        """
        self._animation_frame = (self._animation_frame + 1) % (
            2 * self._blink_frames
        )
        parts = []
        if self.runs and self.show_progress:
            experiment = self._tracker("", ["Experiment"])
            states = [status for _, status in self._group_rows()]
            experiment.add_row(
                Text("Experiment"),
                self._dots(states),
                self._counts(Counter(states)),
                self._timer(
                    self.session_elapsed
                    if self.session_elapsed is not None
                    else monotonic() - self.session_started,
                    self.session_elapsed is None,
                ),
                style="dim italic"
                if all(s in {"done", "failed", "interrupted"} for s in states)
                else None,
            )
            parts.extend((experiment, Text(""), self.group_view(), Text("")))

        if self.show_progress or not self.runs:
            parts.append(self.run_view())
        if self.runs and self.show_metrics:
            parts.extend((Text(""), self.experiment_metrics()))

        return Group(*parts)

    _state_fields = (
        "runs",
        "started",
        "elapsed",
        "windows",
        "restored",
        "session_started",
        "session_elapsed",
        "details",
        "results",
        "show_progress",
        "show_metrics",
        "epochs",
        "stagnant",
        "horizons",
        "run_name",
        "phase",
        "count",
        "total",
        "loss",
        "title",
    )

    def options(self):
        return {
            "mode": "live",
            "enabled": self.enabled,
            "preview": self.preview,
            "final_report": self.final_report,
            "refresh_per_second": self.refresh_per_second,
        }

    def snapshot(self):
        fields = {name: getattr(self, name) for name in self._state_fields}
        return {
            "fields": deepcopy(fields),
            "tables": deepcopy(self._table_data),
            "tables_version": self._tables_version,
            "results_version": self._results_version,
        }

    def restore(self, state):
        for name in self._state_fields:
            setattr(self, name, state["fields"][name])
        if state["tables_version"] != self._tables_version:
            self._tables_version = state["tables_version"]
            self._table_data = state["tables"]
            self.tables = self._decode_tables()
        if state["results_version"] != self._results_version:
            self._results_version = state["results_version"]
            self._prepare_metrics()

    def _encode_tables(self):
        encoded = {}
        for name, frame in self.tables.items():
            value = frame.to_dict(orient="split")
            value["index_name"] = frame.index.name
            encoded[str(name)] = value
        return encoded

    def _decode_tables(self):
        tables = {}
        for name, value in self._table_data.items():
            frame = pd.DataFrame(
                value["data"], index=value["index"], columns=value["columns"]
            )
            frame.index.name = value["index_name"]
            tables[name] = frame
        return tables

    def _changed(self, *, force=False):
        """Publishing hook supplied by the producer-side display facade."""
