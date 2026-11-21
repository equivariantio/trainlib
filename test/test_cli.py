import json
from copy import deepcopy
from pathlib import Path

import pytest

from trainlib.cli import experiment, create_parser

EXAMPLES = Path(__file__).resolve().parents[1] / "example" / "cli"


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


@pytest.mark.parametrize("execution", ["serial", "multiprocessing"])
def test_cli_trains_and_summarizes_a_single_run(
    tmp_path: Path, execution: str
) -> None:
    config = json.loads((EXAMPLES / "run.json").read_text())
    group = config["groups"]["training"]
    group["execution"] = {"name": execution}
    if execution == "multiprocessing":
        group["execution"]["kwargs"] = {"max_workers": 1}
    common = group["common"]
    common["data"]["dataset"]["kwargs"]["num_samples"] = 12
    common["estimator"]["kwargs"]["verbose"] = False
    common["reporter"]["kwargs"].update(tensorboard=False)
    common.update(max_epochs=1, chkpt_every=1)
    config["summary"] = {"plots": False, "resamples": 10}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "single"

    args = create_parser().parse_args(
        [
            "experiment",
            "--parameters-file",
            str(path),
            "--output",
            str(output),
            "--quiet",
        ]
    )
    args.func(args)

    manifest = json.loads((output / "experiment.json").read_text())
    (spec,) = manifest["runs"].values()
    assert spec["name"] == "training/default-42"
    assert spec["variant"] == "training/default"
    assert spec["run_group"] == "training"
    assert list(output.glob("runs/*/attempt-*/state.pt"))
    summary = json.loads((output / "analysis" / "summary.json").read_text())
    assert {row["variant"] for row in summary["rows"]} == {spec["variant"]}


def test_example_experiment_expands_named_models_and_keeps_existing_specs(
    tmp_path: Path,
) -> None:
    config = json.loads((EXAMPLES / "experiment.json").read_text())
    original = deepcopy(config)
    initial, _ = experiment.prepare_experiment(
        config, output=tmp_path, base_dir=EXAMPLES
    )
    assert len(initial.runs) == 9
    assert (
        initial.runs["training/mlp-medium-2"]["variant"]
        == "training/mlp-medium"
    )
    assert config == original
    config["expand"]["seed"].append(4)
    extended, _ = experiment.prepare_experiment(
        config, output=tmp_path, base_dir=EXAMPLES
    )
    assert len(extended.runs) == 12
    for name, spec in initial.runs.items():
        assert extended.runs[name] == spec


def test_expansion_cli_keeps_nonseed_factors_separate(tmp_path, monkeypatch):
    from trainlib.run import Run
    from trainlib.runs import run_map
    from trainlib.record import RecordIndex

    class Evaluation(Run):
        def execute(self, directory, **kwargs):
            return RecordIndex(), {"test": {"score": self.config["value"]}}

    monkeypatch.setitem(run_map, "grid_evaluation", Evaluation)
    result = experiment.run(
        {
            "output": str(tmp_path / "grid"),
            "run_common": {"label": "inherited"},
            "expand": {"seed": [1, 2]},
            "groups": {
                "grid": {"run": "grid_evaluation", "expand": {"value": [3, 5]}}
            },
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
