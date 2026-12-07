"""Session-based plotting constructs."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING
from pathlib import Path
from contextlib import AbstractContextManager
from collections.abc import Mapping, Callable, Sequence

import numpy as np
import matplotlib.pyplot as plt
from numpy.typing import NDArray, ArrayLike

from trainlib.run import RunConfig
from trainlib.record import (
    RecordIndex,
    RecordProcessor,
)
from trainlib.objective import ObjectiveData
from trainlib.utils.plot import use_style, save_figure, plot_run_summary
from trainlib.utils.type import AxesArray, SubplotsKwargs

if TYPE_CHECKING:
    from trainlib.trainer import Trainer
    from trainlib.dataloader import DataLoader

type RecordFigure = Callable[[RecordIndex], plt.Figure]

type PlotArray = NDArray[Any]
type PredictionBatch[D] = Callable[[D], tuple[PlotArray, PlotArray]]
type SubplotFn = Callable[[plt.Axes, int, PlotArray, PlotArray], None]
type ContextFn = Callable[[plt.Axes, str], None]


class Plotter[D: ObjectiveData, O](RecordProcessor):
    """Manager class for generating record plots.

    Workflow subclasses specialize the observation type ``O`` and interpret
    ``records`` for plots.

    History plots can take a RecordIndex alone,
    including saved run records. Prediction plots accept saved prediction_data
    or use a backend Plotter with a Trainer, loaders and kw_to_actual.
    Channels supply history metrics for both live/offline use.

    TODOs:

    - best fit lines for plots and residuals (compare to ideal lines in each
      case)
    - show val options across columns; preview how val is changing across
      natural training, and what the best will look (so plot like uniform
      intervals broken over the training epochs at 0, 50, 100, 150, ... and
      highlight the best one, even if that's not actually the single best
      epoch)
    - Implement data and dimension limits; in the instance dataloaders have
      huge numbers of samples or labels are high-dimensional
    """

    @classmethod
    def domain_defaults(cls, domain: Mapping[str, Any]) -> dict[str, Any]:
        """Constructor defaults inferred from experiment domain metadata."""
        return {}

    def __init__(
        self,
        trainer: Trainer[D, Any, Any, Any, O, Any] | None = None,
        dataloaders: list[DataLoader[Any, D]] | None = None,
        kw_to_actual: Callable[[D], ArrayLike] | None = None,
        dataloader_labels: list[str] | None = None,
        *,
        record_index: RecordIndex | None = None,
        prediction_data: (
            Mapping[str, tuple[ArrayLike, ArrayLike]] | None
        ) = None,
        method_labels: Mapping[str, str] | None = None,
    ) -> None:
        if record_index is None:
            if trainer is None:
                raise ValueError("Provide a record_index or Trainer")
            record_index = trainer.record_index
        elif trainer is not None and record_index is not trainer.record_index:
            raise ValueError(
                "Use a separate Plotter for a different record index"
            )

        super().__init__(record_index)
        self.method_labels = dict(method_labels or {})
        self.trainer = trainer
        self.dataloaders = dataloaders or []
        self.dataloader_labels = dataloader_labels or list(
            map(str, range(1, len(self.dataloaders) + 1))
        )

        if len(self.dataloader_labels) != len(self.dataloaders):
            raise ValueError("Provide one label per dataloader")

        self.kw_to_actual = kw_to_actual

        self._data_tuples: list[tuple[PlotArray, PlotArray, str]] | None = None
        if prediction_data is not None:
            if trainer is not None or self.dataloaders:
                raise ValueError(
                    "Use either saved predictions or live inference"
                )
            if not prediction_data:
                raise ValueError("Provide nonempty saved prediction groups")

            self._data_tuples = []
            for label, (actual, predicted) in prediction_data.items():
                actual = self._as_array(actual)
                predicted = self._as_array(predicted)

                if (
                    actual.shape != predicted.shape
                    or actual.ndim == 0
                    or not len(actual)
                ):
                    raise ValueError(
                        "Saved targets/predictions must have matching "
                        "nonempty batch shapes"
                    )

                self._data_tuples.append(
                    (
                        actual.reshape(len(actual), -1),
                        predicted.reshape(len(predicted), -1),
                        label,
                    )
                )

    def write_run(self, output: str | Path) -> None:
        """Write standard record-based plots for the current session."""
        self.write_diagnostics(output)

    def write_summary(
        self, summary: Mapping[str, Any], output: str | Path
    ) -> None:
        """Plot aggregated run performance for the provided summary."""
        plot_run_summary(
            summary,
            Path(output) / "performance.pdf",
            method_labels=self.method_labels,
        )

    def comparison_runs(
        self, runs: Mapping[str, RunConfig]
    ) -> Sequence[str] | None:
        """Provide expected record loads needed for comparison progress.

        Return run names when the selection is known before loading records.
        """
        return None

    def comparison_records(self, records: RecordIndex) -> RecordIndex:
        """Select records to retain in the comparison cache."""
        return records

    def write_comparison(
        self,
        runs: Mapping[str, RunConfig],
        load_records: Callable[[str], RecordIndex],
        output: str | Path,
    ) -> None:
        """Optionally write figures comparing saved observations across runs.

        ``Experiment`` invokes this method once for all completed runs, then
        individually for the runs in each ``RunGroup``. The ``runs`` map
        provides named trial configs, and``load_records`` is a lazy retrieval
        function for a given trial's ``RecordIndex`` (using its name).

        In the ``Plotter`` base, this method is just an entry point for
        optional downstream specialization of additional comparisons (e.g.,
        paired predictions). Nothing is otherwise required here, and
        invocations elsewhere therefore won't complain if this isn't defined.
        """
        pass

    def write_diagnostics(
        self, output: str | Path, *, session: str = "train"
    ) -> None:
        """Write session epoch-wise metric traces from reportable channels."""
        output = Path(output)
        with use_style():
            if session in self.sessions and self.metric_groups(session):
                figure, _ = self.estimator_diagnostic(session_name=session)
                save_figure(figure, output / "learning-curves.pdf")

    @staticmethod
    def _as_array(value: ArrayLike) -> PlotArray:
        return np.asarray(value)

    def _prediction_session(
        self,
        trainer: Trainer[D, Any, Any, Any, O, Any],
        kw_to_actual: Callable[[D], ArrayLike],
    ) -> AbstractContextManager[PredictionBatch[D]]:
        """Provide a batch prediction function in the backend's eval mode."""
        raise ValueError("Use a backend Plotter for live inference")

    @property
    def data_tuples(self) -> list[tuple[PlotArray, PlotArray, str]]:
        """Prepare and return coupled prediction-target tuples.

        This method iterates over attached dataloaders, collects predictions
        from the ``Trainer's`` estimator for each batch, and bundles them with
        expected outputs (labels). The resulting set of tuples are set
        internally as well as returned, serving as the base for many of the
        plot variations that reveal model performance.
        """
        if self._data_tuples is not None:
            return self._data_tuples

        if (
            self.trainer is None
            or self.kw_to_actual is None
            or not self.dataloaders
        ):
            raise ValueError(
                "Prediction plots require saved predictions or a "
                "Trainer, loaders and kw_to_actual"
            )

        data_tuples = []
        named_loaders = zip(
            self.dataloaders, self.dataloader_labels, strict=True
        )
        session = self._prediction_session(self.trainer, self.kw_to_actual)
        with session as predict:
            for loader, label in named_loaders:
                actual, output = [], []
                for batch in loader:
                    target, prediction = predict(batch)
                    actual.append(target.reshape(len(target), -1))
                    output.append(prediction.reshape(len(prediction), -1))

                if not actual:
                    raise ValueError(f"Cannot plot empty loader: {label}")

                data_tuples.append(
                    (np.concatenate(actual), np.concatenate(output), label)
                )

        self._data_tuples = data_tuples
        return self._data_tuples

    def get_transposed_handles_labels(self, ax: plt.Axes) -> tuple[list, list]:
        # transpose legend layout for more natural view
        handles, labels = ax.get_legend_handles_labels()
        handles = handles[::2] + handles[1::2]
        labels = labels[::2] + labels[1::2]

        return handles, labels

    def _lstsq_dim(
        self, dim_actual: PlotArray, dim_output: PlotArray
    ) -> tuple[float, float]:
        design = np.column_stack((dim_actual, np.ones(len(dim_actual))))
        slope, intercept = np.linalg.lstsq(design, dim_output, rcond=None)[0]
        return float(slope), float(intercept)

    def _prepare_figure_kwargs(
        self,
        rows: int,
        cols: int,
        row_size: int | float = 2,
        col_size: int | float = 4,
        figure_kwargs: SubplotsKwargs | None = None,
    ) -> SubplotsKwargs:
        default_figure_kwargs = {
            "sharex": True,
            "figsize": (col_size * cols, row_size * rows),
        }
        figure_kwargs = {
            **default_figure_kwargs,
            **(figure_kwargs or {}),
        }

        return figure_kwargs

    def _prepare_subplot_kwargs(
        self,
        subplot_kwargs: dict | None = None,
    ) -> dict:
        default_subplot_kwargs = {}
        subplot_kwargs = {
            **default_subplot_kwargs,
            **(subplot_kwargs or {}),
        }

        return subplot_kwargs

    def _prepare_gof_kwargs(
        self,
        gof_kwargs: dict | None = None,
    ) -> dict:
        default_gof_kwargs = {"alpha": 0.5}
        gof_kwargs = {
            **default_gof_kwargs,
            **(gof_kwargs or {}),
        }

        return gof_kwargs

    def _create_subplots(
        self,
        rows: int,
        cols: int,
        row_size: int | float = 2,
        col_size: int | float = 4,
        figure_kwargs: SubplotsKwargs | None = None,
    ) -> tuple[plt.Figure, AxesArray]:
        figure_kwargs: SubplotsKwargs = self._prepare_figure_kwargs(
            rows,
            cols,
            row_size=row_size,
            col_size=col_size,
            figure_kwargs=figure_kwargs,
        )
        fig, axes = plt.subplots(
            rows,
            cols,
            squeeze=False,
            **figure_kwargs,
        )  # ty:ignore[no-matching-overload]

        return fig, axes

    def _plot_base(
        self,
        subplot_fn: SubplotFn,
        context_fn: ContextFn,
        row_size: int | float = 2,
        col_size: int | float = 4,
        norm_samples: bool = False,
        combine_dims: bool = True,
        figure_kwargs: SubplotsKwargs | None = None,
    ) -> tuple[plt.Figure, AxesArray]:
        """Prepare plot base objects.

        Note: transform samples in dataloader definitions beforehand if you
        want to change data

        .. todo::

            Merge in logic from general diagnostics, allowing collapse from
            either dim and transposing.

            Later: multi-trial error bars, or at least the ability to pass that
            downstream

        Args:
            row_size:
            col_size:
            figure_kwargs:
            subplot_kwargs:
            gof_kwargs:

        Returns:
            matplotlib figure, array of subplot axes
        """
        ndims = self.data_tuples[0][0].shape[-1]
        fig, axes = self._create_subplots(
            rows=len(self.data_tuples),
            cols=1 if (norm_samples or combine_dims) else ndims,
            row_size=row_size,
            col_size=col_size,
            figure_kwargs=figure_kwargs,
        )

        for axes_row, data_tuple in zip(axes, self.data_tuples, strict=True):
            actual, output, loader_label = data_tuple

            if norm_samples:
                actual = np.linalg.norm(actual, axis=1, keepdims=True)
                output = np.linalg.norm(output, axis=1, keepdims=True)

            for dim in range(ndims):
                ax = axes_row[0 if combine_dims else dim]
                subplot_fn(ax, dim, actual, output)

                add_plot_context = (
                    norm_samples  # dim=0 implicit b/c we break
                    or not combine_dims  # add to every subplot across grid
                    or combine_dims
                    and dim == ndims - 1  # wait for last dim
                )

                # always exec plot logic if not combining, o/w exec just once
                if add_plot_context:
                    context_fn(ax, loader_label)

                    # transpose legend layout for more natural view
                    if norm_samples or not combine_dims:
                        ax.legend()
                    else:
                        handles, labels = self.get_transposed_handles_labels(
                            ax
                        )
                        ax.legend(handles, labels, ncols=2)

                # break dimension loop if collapsed by norm
                if norm_samples:
                    break

        return fig, axes

    def plot_actual_output(
        self,
        row_size: int | float = 2,
        col_size: int | float = 4,
        norm_samples: bool = False,
        combine_dims: bool = True,
        figure_kwargs: SubplotsKwargs | None = None,
        subplot_kwargs: dict | None = None,
        gof_kwargs: dict | None = None,
    ) -> tuple[plt.Figure, AxesArray]:
        """Plot residual distribution."""
        subplot_kwargs = self._prepare_subplot_kwargs(subplot_kwargs)
        gof_kwargs = self._prepare_gof_kwargs(gof_kwargs)
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

        def subplot_fn(
            ax: plt.Axes, dim: int, actual: PlotArray, output: PlotArray
        ) -> None:
            dim_color = colors[dim % len(colors)]
            group_name = "norm" if norm_samples else f"$d_{dim}$"

            dim_actual = actual[:, dim]
            dim_output = output[:, dim]

            ax.scatter(
                dim_actual,
                dim_output,
                color=dim_color,
                label=group_name,
                **subplot_kwargs,
            )

            # plot goodness of fit line
            m, b = self._lstsq_dim(dim_actual, dim_output)
            ax.plot(
                dim_actual,
                m * dim_actual + b,
                color=dim_color,
                label=f"GoF {group_name}",
                **gof_kwargs,
            )

        def context_fn(ax: plt.Axes, loader_label: str) -> None:
            # plot perfect prediction reference line, y=x
            ax.plot(
                [0, 1],
                [0, 1],
                transform=ax.transAxes,
                c="black",
                alpha=0.2,
            )

            ax.set_title(f"[{loader_label}] True labels vs Predictions")
            ax.set_xlabel("actual")
            ax.set_ylabel("output")

        return self._plot_base(
            subplot_fn,
            context_fn,
            row_size=row_size,
            col_size=col_size,
            norm_samples=norm_samples,
            combine_dims=combine_dims,
            figure_kwargs=figure_kwargs,
        )

    def plot_actual_output_residual(
        self,
        row_size: int | float = 2,
        col_size: int | float = 4,
        order_residuals: bool = False,
        norm_samples: bool = False,
        combine_dims: bool = True,
        figure_kwargs: SubplotsKwargs | None = None,
        subplot_kwargs: dict | None = None,
        gof_kwargs: dict | None = None,
    ) -> tuple[plt.Figure, AxesArray]:
        """Plot prediction residuals."""
        subplot_kwargs = self._prepare_subplot_kwargs(subplot_kwargs)
        gof_kwargs = self._prepare_gof_kwargs(gof_kwargs)
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

        def subplot_fn(
            ax: plt.Axes, dim: int, actual: PlotArray, output: PlotArray
        ) -> None:
            dim_color = colors[dim % len(colors)]
            group_name = "norm" if norm_samples else f"$d_{dim}$"

            dim_actual = actual[:, dim]
            dim_output = output[:, dim]

            residuals = dim_actual - dim_output
            X, Y = dim_actual, residuals

            if order_residuals:
                X = range(1, len(residuals) + 1)
                Y = residuals[residuals.argsort()]

            ax.scatter(
                X,
                Y,
                color=dim_color,
                label=group_name,
                **subplot_kwargs,
            )

            # plot goodness of fit line
            if not order_residuals:
                m, b = self._lstsq_dim(dim_actual, residuals)
                ax.plot(
                    dim_actual,
                    m * dim_actual + b,
                    color=dim_color,
                    label=f"GoF {group_name}",
                    **gof_kwargs,
                )

        def context_fn(ax: plt.Axes, loader_label: str) -> None:
            # compare residuals to y=0
            ax.axhline(y=0, c="black", alpha=0.2)

            ax.set_title(f"[{loader_label}] Prediction residuals")
            ax.set_xlabel("actual")
            ax.set_ylabel("residual")

        return self._plot_base(
            subplot_fn,
            context_fn,
            row_size=row_size,
            col_size=col_size,
            norm_samples=norm_samples,
            combine_dims=combine_dims,
            figure_kwargs=figure_kwargs,
        )

    def plot_actual_output_residual_dist(
        self,
        row_size: int | float = 2,
        col_size: int | float = 4,
        norm_samples: bool = False,
        combine_dims: bool = True,
        figure_kwargs: SubplotsKwargs | None = None,
        subplot_kwargs: dict | None = None,
        gof_kwargs: dict | None = None,
    ) -> tuple[plt.Figure, AxesArray]:
        """Plot residual distribution."""
        subplot_kwargs = self._prepare_subplot_kwargs(subplot_kwargs)
        gof_kwargs = self._prepare_gof_kwargs(gof_kwargs)
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

        def subplot_fn(
            ax: plt.Axes, dim: int, actual: PlotArray, output: PlotArray
        ) -> None:
            dim_color = colors[dim % len(colors)]
            group_name = "norm" if norm_samples else f"$d_{dim}$"

            dim_actual = actual[:, dim]
            dim_output = output[:, dim]

            N = len(dim_actual)
            residuals = dim_actual - dim_output

            _, _, patches = ax.hist(
                np.abs(residuals),
                bins=int(np.sqrt(N)),
                density=True,
                alpha=0.3,
                color=dim_color,
                label=group_name,
                **subplot_kwargs,
            )

            mu = np.abs(residuals).mean().item()
            ax.axvline(mu, linestyle=":", c=dim_color, label=f"$\\mu_{dim}$")

        def context_fn(ax: plt.Axes, loader_label: str) -> None:
            ax.set_title(f"[{loader_label}] Residual distribution")
            ax.set_xlabel("actual")
            ax.set_ylabel("residual (density)")

        return self._plot_base(
            subplot_fn,
            context_fn,
            row_size=row_size,
            col_size=col_size,
            norm_samples=norm_samples,
            combine_dims=combine_dims,
            figure_kwargs=figure_kwargs,
        )

    def estimator_diagnostic(
        self,
        row_size: int | float = 2,
        col_size: int | float = 4,
        session_name: str | None = None,
        combine_groups: bool = False,
        combine_metrics: bool = False,
        transpose_layout: bool = False,
        figure_kwargs: SubplotsKwargs | None = None,
    ) -> tuple[plt.Figure, AxesArray]:
        groups = self.metric_groups(session_name)
        if not groups:
            raise ValueError("No reportable channel metrics to plot")
        metric_names = list(
            dict.fromkeys(
                name for metrics in groups.values() for name in metrics
            )
        )
        num_metrics = len(metric_names)
        # colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

        rows = 1 if combine_groups else len(groups)
        cols = 1 if combine_metrics else num_metrics
        if transpose_layout:
            rows, cols = cols, rows

        fig, axes = self._create_subplots(
            rows=rows,
            cols=cols,
            row_size=row_size,
            col_size=col_size,
            figure_kwargs=figure_kwargs,
        )
        if transpose_layout:
            axes = axes.T

        for i, group_name in enumerate(groups):
            axes_row = axes[0 if combine_groups else i]
            group_metrics = groups[group_name]

            for metric_name in group_metrics:
                j = metric_names.index(metric_name)
                ax = axes_row[0 if combine_metrics else j]

                metric_dict = group_metrics[metric_name]
                metric_data = np.array(
                    [(k, v) for k, v in metric_dict.items()]
                )

                if combine_groups and combine_metrics:
                    label = f"{group_name}-{metric_name}"
                    title_prefix = "all"
                elif combine_groups:
                    label = group_name
                    title_prefix = metric_name
                # elif combine_metrics:
                else:
                    label = metric_name
                    title_prefix = group_name
                # else:
                #     label = ""
                #     title_prefix = f"{group_name},{metric_name}"

                ax.plot(
                    metric_data[:, 0],
                    metric_data[:, 1],
                    label=label,
                    # color=colors[j],
                )

                ax.set_title(f"[{title_prefix}] Metrics over epochs")
                ax.set_xlabel("epoch")
                ax.set_ylabel("value")
                ax.legend()

        if not combine_groups and not combine_metrics:
            for i, group_metrics in enumerate(groups.values()):
                for j, metric_name in enumerate(metric_names):
                    if metric_name not in group_metrics:
                        axes[i, j].set_visible(False)

        return fig, axes
