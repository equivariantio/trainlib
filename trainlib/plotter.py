from typing import Any
from collections.abc import Callable

import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from torch import Tensor

from trainlib.trainer import Trainer
from trainlib.estimator import EstimatorKwargs
from trainlib.dataloader import EstimatorDataLoader
from trainlib.utils.type import AxesArray, SubplotsKwargs

type SubplotFn = Callable[[plt.Axes, int, Tensor, Tensor], None]
type ContextFn = Callable[[plt.Axes, str], None]


class Plotter[Kw: EstimatorKwargs]:
    """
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

    def __init__(
        self,
        trainer: Trainer[Any, Kw],
        dataloaders: list[EstimatorDataLoader[Any, Kw]],
        kw_to_actual: Callable[[Kw], Tensor],
        dataloader_labels: list[str] | None = None,
    ) -> None:
        self.trainer = trainer
        self.dataloaders = dataloaders
        self.dataloader_labels = (
            dataloader_labels or list(map(str, range(1, len(dataloaders)+1)))
        )
        self.kw_to_actual = kw_to_actual

        self._outputs: list[list[Tensor]] | None = None
        self._metrics: list[list[dict[str, float]]] | None = None

        self._data_tuples = None

    @property
    def data_tuples(self) -> list[tuple[Tensor, Tensor, str]]:
        """
        Produce data items; to be cached. Zip later with axes
        """

        self.trainer.estimator.eval()

        if self._data_tuples is not None:
            return self._data_tuples

        data_tuples = []
        for i, loader in enumerate(self.dataloaders):
            label = self.dataloader_labels[i]

            actual = [
                self.kw_to_actual(batch_kwargs).detach().cpu()
                for batch_kwargs in loader
            ]
            actual = torch.cat([ai.reshape(*([*ai.shape]+[1])[:2]) for ai in actual])

            output = [
                self.trainer.estimator(**batch_kwargs)[0].detach().cpu()
                for batch_kwargs in loader
            ]
            output = torch.cat([oi.reshape(*([*oi.shape]+[1])[:2]) for oi in output])

            data_tuples.append((actual, output, label))

        self._data_tuples = data_tuples

        return self._data_tuples

    def get_transposed_handles_labels(
        self,
        ax: plt.Axes
    ) -> tuple[list, list]:
        # transpose legend layout for more natural view
        handles, labels = ax.get_legend_handles_labels()
        handles = handles[::2] + handles[1::2]
        labels = labels[::2] + labels[1::2]

        return handles, labels

    def _lstsq_dim(
        self,
        dim_actual: Tensor,
        dim_output: Tensor
    ) -> tuple[Tensor, Tensor]:
        A = torch.stack(
            [dim_actual, torch.ones_like(dim_actual)],
            dim=1
        )
        m, b = torch.linalg.lstsq(A, dim_output).solution

        return m, b

    def _prepare_figure_kwargs(
        self,
        rows: int,
        cols: int,
        row_size: int | float = 2,
        col_size: int | float = 4,
        figure_kwargs: SubplotsKwargs | None = None,
    ) -> SubplotsKwargs:
        """
        """

        default_figure_kwargs = {
            "sharex": True,
            "figsize": (col_size*cols, row_size*rows),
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
        """
        """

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
        """
        """

        default_gof_kwargs = {
            "alpha": 0.5
        }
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
        """
        """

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
        """
        Note: transform samples in dataloader definitions beforehand if you
        want to change data

        .. todo::

            Merge in logic from general diagnostics, allowing collapse from
            either dim and transposing.

            Later: multi-trial error bars, or at least the ability to pass that
            downstream

        Parameters:
            row_size:
            col_size:
            figure_kwargs:
            subplot_kwargs:
            gof_kwargs:
        """
        
        ndims = self.data_tuples[0][0].size(-1)
        fig, axes = self._create_subplots(
            rows=len(self.dataloaders),
            cols=1 if (norm_samples or combine_dims) else ndims,
            row_size=row_size,
            col_size=col_size,
            figure_kwargs=figure_kwargs,
        )

        for axes_row, data_tuple in zip(axes, self.data_tuples, strict=True):
            actual, output, loader_label = data_tuple

            if norm_samples:
                actual = actual.norm(dim=1, keepdim=True)
                output = output.norm(dim=1, keepdim=True)

            for dim in range(ndims):
                ax = axes_row[0 if combine_dims else dim]
                subplot_fn(ax, dim, actual, output)

                add_plot_context = (
                    norm_samples  # dim=0 implicit b/c we break
                    or not combine_dims  # add to every subplot across grid
                    or combine_dims and dim == ndims-1  # wait for last dim
                )

                # always exec plot logic if not combining, o/w exec just once
                if add_plot_context:
                    context_fn(ax, loader_label)

                    # transpose legend layout for more natural view
                    if norm_samples or not combine_dims:
                        ax.legend()
                    else:
                        handles, labels = self.get_transposed_handles_labels(ax)
                        ax.legend(handles, labels, ncols=2)

                # break dimension loop if collapsed by norm
                if norm_samples:
                    break

        return fig, axes

    # def plot_ordered(...): ...
    #     """
    #     Simple ordered view of output dimensions, with actual and output
    #     overlaid.
    #     """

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
        """
        Plot residual distribution.
        """

        subplot_kwargs = self._prepare_subplot_kwargs(subplot_kwargs)
        gof_kwargs = self._prepare_gof_kwargs(gof_kwargs)
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

        def subplot_fn(
            ax: plt.Axes, dim: int, actual: Tensor, output: Tensor
        ) -> None:
            dim_color = colors[dim % len(colors)]
            group_name = "norm" if norm_samples else f"$d_{dim}$"

            dim_actual = actual[:, dim]
            dim_output = output[:, dim]

            ax.scatter(
                dim_actual, dim_output,
                color=dim_color,
                label=group_name,
                **subplot_kwargs,
            )

            # plot goodness of fit line
            m, b = self._lstsq_dim(dim_actual, dim_output)
            ax.plot(
                dim_actual, m * dim_actual + b,
                color=dim_color,
                label=f"GoF {group_name}",
                **gof_kwargs,
            )

        def context_fn(ax: plt.Axes, loader_label: str) -> None:
            # plot perfect prediction reference line, y=x
            ax.plot(
                [0, 1], [0, 1],
                transform=ax.transAxes,
                c="black",
                alpha=0.2,
            )

            ax.set_title(
                f"[{loader_label}] True labels vs Predictions"
            )
            ax.set_xlabel("actual")
            ax.set_ylabel("output")

        return self._plot_base(
            subplot_fn, context_fn,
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
        """
        Plot prediction residuals.
        """

        subplot_kwargs = self._prepare_subplot_kwargs(subplot_kwargs)
        gof_kwargs = self._prepare_gof_kwargs(gof_kwargs)
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

        def subplot_fn(
            ax: plt.Axes, dim: int, actual: Tensor, output: Tensor
        ) -> None:
            dim_color = colors[dim % len(colors)]
            group_name = "norm" if norm_samples else f"$d_{dim}$"

            dim_actual = actual[:, dim]
            dim_output = output[:, dim]

            residuals = dim_actual - dim_output
            X, Y = dim_actual, residuals

            if order_residuals:
                X = range(1, residuals.size(0)+1)
                Y = residuals[residuals.argsort()]

            ax.scatter(
                X, Y,
                color=dim_color,
                label=group_name,
                **subplot_kwargs,
            )

            # plot goodness of fit line
            if not order_residuals:
                m, b = self._lstsq_dim(dim_actual, residuals)
                ax.plot(
                    dim_actual, m * dim_actual + b,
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
            subplot_fn, context_fn,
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
        """
        Plot residual distribution.
        """

        subplot_kwargs = self._prepare_subplot_kwargs(subplot_kwargs)
        gof_kwargs = self._prepare_gof_kwargs(gof_kwargs)
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

        def subplot_fn(
            ax: plt.Axes, dim: int, actual: Tensor, output: Tensor
        ) -> None:
            dim_color = colors[dim % len(colors)]
            group_name = "norm" if norm_samples else f"$d_{dim}$"

            dim_actual = actual[:, dim]
            dim_output = output[:, dim]

            N = dim_actual.size(0)
            residuals = dim_actual - dim_output

            _, _, patches = ax.hist(
                residuals.abs(),
                bins=int(np.sqrt(N)),
                density=True,
                alpha=0.3,
                color=dim_color,
                label=group_name,
                **subplot_kwargs
            )

            mu = residuals.abs().mean().item()
            ax.axvline(mu, linestyle=":", c=dim_color, label=f"$\\mu_{dim}$")

        def context_fn(ax: plt.Axes, loader_label: str) -> None:
            ax.set_title(f"[{loader_label}] Residual distribution")
            ax.set_xlabel("actual")
            ax.set_ylabel("residual (density)")

        return self._plot_base(
            subplot_fn, context_fn,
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
        session_map = self.trainer._event_log
        session_name = session_name or next(iter(session_map))
        groups = session_map[session_name]
        num_metrics = len(groups[next(iter(groups))])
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

            for j, metric_name in enumerate(group_metrics):
                ax = axes_row[0 if combine_metrics else j]

                metric_dict = group_metrics[metric_name]
                metric_data = np.array([
                    (k, np.mean(v)) for k, v in metric_dict.items()
                ])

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

        return fig, axes

    def estimator_table(
        self, session_name: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        group_tables = {}
        session_map = self.trainer._event_log
        session_name = session_name or next(iter(session_map))
        groups = session_map[session_name]

        for  group_name in groups:
            group_metrics = groups[group_name]
            group_series = []

            for metric_name in group_metrics:
                metric_dict = group_metrics[metric_name]
                metric_data = np.array([
                    (k, np.mean(v)) for k, v in metric_dict.items()
                ])

                metric_series = pd.Series(
                    metric_data[:, 1],
                    index=metric_data[:, 0],
                    name=metric_name
                )
                # group_metric_data[group_name][metric_name] = metric_data
                group_series.append(metric_series)

            group_tables[group_name] = pd.concat(group_series, axis=1)

        return group_tables
