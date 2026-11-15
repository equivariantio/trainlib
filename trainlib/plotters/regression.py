"""Prediction figures from regression observations."""

from typing import Any
from pathlib import Path
from collections.abc import Mapping

from trainlib.record import RecordIndex
from trainlib.plotter import Plotter
from trainlib.utils.plot import use_style, save_figure
from trainlib.channels.regression import (
    RegressionChannel,
    RegressionObservation,
)


class RegressionPlotter(Plotter[Any, RegressionObservation]):
    """Interpret final RegressionChannel observations."""

    def __init__(
        self,
        record_index: RecordIndex,
        *,
        method_labels: Mapping[str, str] | None = None,
    ) -> None:
        final = record_index.select(
            session="final", channel=RegressionChannel.name
        )
        pairs = {
            group: RegressionChannel.prediction_pair(
                events.values(RegressionChannel)
            )
            for (group,), events in final.group_by("group").items()
        }

        super().__init__(
            record_index=record_index,
            prediction_data=pairs or None,
            method_labels=method_labels,
        )

    def write_run(self, output: str | Path) -> None:
        """Write standard histories and regression prediction diagnostics."""
        super().write_run(output)
        self.write_predictions(output)

    def write_predictions(self, output: str | Path) -> None:
        """Write prediction/residual plots when final observations exist."""
        if self._data_tuples is None:
            return

        output = Path(output)
        with use_style():
            plots = (
                ("actual-predicted", self.plot_actual_output),
                ("residuals", self.plot_actual_output_residual),
                (
                    "residual-distribution",
                    self.plot_actual_output_residual_dist,
                ),
            )
            for name, plot in plots:
                save_figure(plot()[0], output / f"{name}.pdf")
