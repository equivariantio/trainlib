import re
from pathlib import Path

from trainlib.utils.tables import write_publication_table


def test_publication_table_filters_orders_and_ranks_methods(
    tmp_path: Path,
) -> None:
    rows = [
        {
            "variant": method,
            "scope": "overall",
            "metric": metric,
            "mean": mean,
            "std": 0.01234,
        }
        for method, rmse, r2 in (
            ("middle", 0.12346, 0.8),
            ("other", 0.12349, 0.8),
            ("best", 0.12344, 0.75),
            ("omitted", 0.0, 1.0),
        )
        for metric, mean in (("rmse", rmse), ("r2", r2), ("bias[group]", 0.0))
    ]
    write_publication_table(
        {"rows": rows},
        tmp_path,
        methods=("other", "best", "middle"),
        method_labels={"best": "Best & fastest"},
        exclude_metrics=("bias",),
        directions={"r2": "max"},
        decimals=3,
    )

    mean = (tmp_path / "summary_publication_table.tex").read_text()
    other, best, middle = [
        line
        for line in mean.splitlines()
        if line.startswith(("other &", "Best", "middle &"))
    ]
    assert other.startswith("other &")
    assert best.startswith(r"Best \& fastest &")
    assert middle.startswith("middle &")
    assert "omitted" not in mean
    assert "bias" not in mean
    assert r"\mathbf{0.1234}" in best
    assert r"\underline{0.1235}" in middle
    assert r"$0.1235$" in other
    assert r"\mathbf{0.8000}" in other and r"\mathbf{0.8000}" in middle
    assert r"\underline{0.7500}" in best

    deviation = (tmp_path / "summary_publication_sd_table.tex").read_text()
    assert r"\pm" not in mean
    assert r"\shortstack{$\mathbf{0.123}$\\$\pm 0.012$}" in deviation
    for suffix in ("", "_sd"):
        stem = f"summary_publication{suffix}"
        wrapper = (tmp_path / f"{stem}.tex").read_text()
        assert rf"\input{{{stem}_table.tex}}" in wrapper


def test_folded_table_keeps_five_scopes_in_one_full_width_grid(
    tmp_path: Path,
) -> None:
    scopes = ["First", "Second", "Third", "Fourth", "Overall"]
    rows = [
        {"variant": "baseline", "scope": scope, "metric": "rmse", "mean": 1.0}
        for scope in scopes
    ]
    write_publication_table({"rows": rows}, tmp_path, fold_table=True)
    source = (tmp_path / "summary_publication_table.tex").read_text()
    panels = [
        re.findall(r"\\multicolumn\{(\d+)\}\{c\}\{([^}]+)\}", line)
        for line in source.splitlines()
        if line.startswith("Method &")
    ]

    assert [[label for _, label in panel] for panel in panels] == [
        scopes[:3],
        scopes[3:],
    ]
    widths = [sum(int(span) for span, _ in panel) for panel in panels]
    assert widths[0] == widths[1]
    assert source.count(r"\begin{tabular}") == 1
    assert source.count("baseline &") == 2
    assert r"\begin{adjustbox}{max width=\linewidth}" in source
