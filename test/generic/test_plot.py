from pathlib import Path

import pytest
import matplotlib as mpl
import matplotlib.pyplot as plt

from trainlib.utils.plot import use_style, plot_run_summary


def test_trainlib_style_override_takes_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    style = tmp_path / "trainlib.mplstyle"
    style.write_text("lines.linewidth: 7\n")
    monkeypatch.setenv("TRAINLIB_PLOT_STYLE", str(style))
    monkeypatch.setenv("DOMAINLIB_PLOT_STYLE", "default")

    with use_style():
        assert mpl.rcParams["lines.linewidth"] == 7


@pytest.mark.filterwarnings("error:constrained_layout not applied")
@pytest.mark.parametrize("extension", ["pdf", "svg"])
def test_summary_export_fits_long_variant_labels(tmp_path, extension):
    path = tmp_path / f"performance.{extension}"
    open_figures = plt.get_fignums()
    plot_run_summary(
        {
            "rows": [
                {
                    "scope": "test",
                    "metric": metric,
                    "variant": "training/" + "long_configuration_" * 6,
                    "mean": 1.0,
                    "ci_low": 0.9,
                    "ci_high": 1.1,
                }
                for metric in ("mse", "mae", "r2")
            ]
        },
        path,
    )

    assert path.stat().st_size > 0
    assert plt.get_fignums() == open_figures
