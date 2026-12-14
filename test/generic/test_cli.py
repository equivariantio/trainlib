import json
from pathlib import Path

import pytest

from trainlib.cli import experiment
from trainlib.cli.preview import preview


@pytest.mark.parametrize("analyze_only", [False, True])
@pytest.mark.parametrize("quiet", [False, True])
def test_analysis_inherits_cli_display_settings(
    monkeypatch, analyze_only, quiet
):
    from types import SimpleNamespace

    calls = []
    prepared = SimpleNamespace(
        runs={"one": {}},
        runstore=SimpleNamespace(result=lambda spec: {"test": {"mse": 1}}),
        run=lambda **kwargs: {"completed": ["one"], "failures": {}},
        analyze=lambda **kwargs: calls.append(kwargs),
    )
    config = {"summary": {"plots": False}}
    monkeypatch.setattr(
        experiment, "prepare_experiment", lambda *a, **kw: (prepared, config)
    )

    experiment.run(
        config,
        analyze_only=analyze_only,
        quiet=quiet,
        display="plain",
        width=60,
        preview=3,
    )

    (options,) = calls
    assert options["progress"] is (not quiet)
    assert options["display"] == "plain"
    assert options["width"] == 60
    assert options["preview"] == 3
    assert options["plots"] is False


@pytest.mark.parametrize("prepare", [experiment.prepare_experiment, preview])
@pytest.mark.parametrize("group", [{}, {"run": ""}, {"run": 1}])
def test_cli_requires_a_run_executor(prepare, group) -> None:
    with pytest.raises(
        ValueError, match="Run group 'training' requires 'run'"
    ):
        prepare({"groups": {"training": group}})


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_cli_reports_the_missing_backend_extra(backend, monkeypatch):
    monkeypatch.setattr("trainlib.backends.find_spec", lambda name: None)
    with pytest.raises(ModuleNotFoundError, match=rf"trainlib\[{backend}\]"):
        experiment.prepare_experiment(
            {
                "output": "runs",
                "groups": {"training": {"run": f"{backend}_train"}},
            }
        )


def test_expansion_cli_keeps_nonseed_factors_separate(
    tmp_path: Path, monkeypatch
):
    from trainlib.run import Run
    from trainlib.runs import run_map
    from trainlib.record import RecordIndex

    class Evaluation(Run):
        def seed_backend(self, seed: int) -> None:
            pass

        def execute(self, directory, **kwargs):
            return RecordIndex(), {"test": {"score": self.config["value"]}}

    monkeypatch.setitem(run_map, "grid_evaluation", Evaluation)
    result = experiment.run(
        {
            "output": str(tmp_path / "grid"),
            "run_common": {"label": "inherited"},
            "group_common": {"run": "grid_evaluation"},
            "expand": {"seed": [1, 2]},
            "groups": {"grid": {"expand": {"value": [3, 5]}}},
            "summary": {"plots": False, "resamples": 10},
        },
        quiet=True,
    )
    assert len(result["completed"]) == 4
    assert result["failures"] == {}
    rows = result["summary"]["rows"]
    assert len(rows) == 2
    assert {row["mean"] for row in rows} == {3.0, 5.0}
    assert all(row["seeds"] == [1, 2] for row in rows)
    manifest = json.loads((tmp_path / "grid" / "experiment.json").read_text())
    assert {s["factors"]["value"] for s in manifest["runs"].values()} == {3, 5}
    assert {s["seed"] for s in manifest["runs"].values()} == {1, 2}
    assert all(s["label"] == "inherited" for s in manifest["runs"].values())
