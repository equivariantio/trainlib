from pathlib import Path

import pytest
import matplotlib as mpl

from trainlib.utils.plot import use_style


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
            # Explicit styles replace the package default.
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


@pytest.mark.parametrize("failure", ["entry", "body"])
def test_style_context_restores_settings_when_entry_or_body_raises(
    failure: str,
) -> None:
    overrides = {"lines.linewidth": 7.0}
    if failure == "entry":
        overrides["invalid.rcparam"] = 1.0
    error = KeyError if failure == "entry" else RuntimeError

    with mpl.rc_context({"lines.linewidth": 2}):
        with pytest.raises(error):
            with use_style([], **overrides):
                assert mpl.rcParams["lines.linewidth"] == 7.0
                raise RuntimeError("body failed")
        assert mpl.rcParams["lines.linewidth"] == 2
