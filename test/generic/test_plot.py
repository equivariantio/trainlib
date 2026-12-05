from pathlib import Path

import pytest
import matplotlib as mpl
import matplotlib.pyplot as plt

from trainlib.utils.plot import use_style, save_figure, plot_run_summary


def test_explicit_styles_apply_in_order_before_keyword_overrides(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.mplstyle"
    second = tmp_path / "second.mplstyle"
    first.write_text("lines.linewidth: 2\nlines.markersize: 3\n")
    second.write_text("lines.linewidth: 4\nlines.markersize: 5\n")
    styles = [str(first), str(second)]

    with mpl.rc_context({"font.size": 17, "lines.linewidth": 1}):
        with use_style(styles, **{"lines.linewidth": 7.0}):
            assert mpl.rcParams["lines.linewidth"] == 7.0
            assert mpl.rcParams["lines.markersize"] == 5.0

            # explicit styles replace the package defaults
            assert mpl.rcParams["font.size"] == 17
        assert mpl.rcParams["lines.linewidth"] == 1

    assert styles == [str(first), str(second)]


def test_empty_style_list_and_nested_contexts_restore_outer_settings() -> None:
    with mpl.rc_context({"lines.linewidth": 2}):
        with use_style([], **{"lines.linewidth": 4}):
            with use_style([], **{"lines.linewidth": 6}):
                assert mpl.rcParams["lines.linewidth"] == 6
            assert mpl.rcParams["lines.linewidth"] == 4
        assert mpl.rcParams["lines.linewidth"] == 2


@pytest.mark.filterwarnings("error:constrained_layout not applied")
@pytest.mark.parametrize("long_label", [False, True])
@pytest.mark.parametrize("extension", ["pdf", "svg"])
def test_export_grows_only_cramped_layouts(tmp_path, long_label, extension):
    with use_style():
        fig, ax = plt.subplots(figsize=(4, 2))
        label = "metric_" * 20 if long_label else "mse"
        ax.plot([0, 1], [1, 2], label=label)
        ax.set(xlabel="epoch", ylabel="value")
        ax.legend()
        path = tmp_path / f"history.{extension}"

        save_figure(fig, path)

    assert path.stat().st_size > 0
    assert not plt.fignum_exists(fig.number)
    if long_label:
        assert fig.get_figwidth() > 4
        assert fig.get_figheight() > 2
    else:
        assert tuple(fig.get_size_inches()) == (4, 2)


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


@pytest.mark.parametrize("failure", ["entry", "body"])
def test_style_context_restores_settings_when_entry_or_body_raises(
    failure: str,
) -> None:
    overrides = {"lines.linewidth": 7.0}
    if failure == "entry":
        overrides["invalid.rcparam"] = 1.0

    error = KeyError if failure == "entry" else RuntimeError
    with mpl.rc_context({"lines.linewidth": 2}):
        with pytest.raises(error), use_style([], **overrides):
            assert mpl.rcParams["lines.linewidth"] == 7.0
            raise RuntimeError("body failed")

        assert mpl.rcParams["lines.linewidth"] == 2
