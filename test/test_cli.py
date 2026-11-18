import json
from copy import deepcopy
from pathlib import Path

import pytest

from trainlib.cli import experiment, create_parser
from trainlib.run_group import RunGroup
from trainlib.experiment import Experiment
from trainlib.runs.train import TrainRun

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


def test_multiprocessing_execution_runs_standard_training_from_config(
    tmp_path,
):
    config = json.loads((EXAMPLES / "run.json").read_text())
    group = config["groups"]["training"]
    group["execution"] = {
        "name": "multiprocessing",
        "kwargs": {"max_workers": 1},
    }
    common = group["common"]
    common["data"]["dataset"]["kwargs"]["num_samples"] = 12
    common["estimator"]["kwargs"]["verbose"] = False
    common["reporter"]["kwargs"].update(tensorboard=False)
    common.update(max_epochs=1, chkpt_every=1)
    config["summary"] = {"plots": False, "resamples": 10}
    result = experiment.run(config, output=tmp_path / "parallel", quiet=True)
    assert len(result["completed"]) == 1
    assert list((tmp_path / "parallel").glob("runs/*/attempt-*/state.pt"))


def test_cli_dispatches_non_training_experiment(tmp_path, monkeypatch):
    from trainlib.run import Run
    from trainlib.runs import run_map
    from trainlib.record import RecordIndex

    class Evaluation(Run):
        def execute(
            self,
            directory,
            *,
            environment,
            observations,
            progress,
            console,
            output,
        ):
            return RecordIndex(), {"test": {"score": 1.0}}

    monkeypatch.setitem(run_map, "test_evaluation", Evaluation)
    result = experiment.run(
        {
            "output": str(tmp_path / "eval"),
            "groups": {
                "evaluation": {
                    "run": "test_evaluation",
                    "variants": {"raw": {}},
                }
            },
            "expand": {"seed": [7]},
            "summary": {"plots": False, "resamples": 10},
        },
        quiet=True,
    )
    assert len(result["completed"]) == 1
    assert "summary" in result


def test_single_run_uses_experiment_cli(tmp_path: Path) -> None:
    config = json.loads((EXAMPLES / "run.json").read_text())
    common = config["groups"]["training"]["common"]
    common["data"]["dataset"]["kwargs"]["num_samples"] = 12
    common["estimator"]["kwargs"]["verbose"] = False
    common["reporter"]["kwargs"].update(tensorboard=False)
    common.update(max_epochs=1, chkpt_every=1)
    config["summary"] = {"plots": False, "resamples": 10}
    path = tmp_path / "experiment.json"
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
    assert list(output.glob("runs/*/attempt-*/state.pt"))
    assert (output / "analysis" / "summary.json").is_file()


def test_cli_exposes_only_experiment():
    with pytest.raises(SystemExit):
        create_parser().parse_args(["train", "--parameters-json", "{}"])


def test_group_seed_expansion_matches_explicit_runs_and_extends_stably(
    tmp_path: Path,
) -> None:
    config = json.loads((EXAMPLES / "experiment.json").read_text())
    original = deepcopy(config)
    group_config = config["groups"]["training"]
    group = RunGroup(
        TrainRun, group_config["variants"], common=group_config["common"]
    )
    initial = Experiment(
        tmp_path,
        {"training": group},
        expand={"seed": config["expand"]["seed"]},
    )
    assert len(initial.runs) == 9
    assert (
        initial.runs["training/mlp-medium-2"]["variant"]
        == "training/mlp-medium"
    )
    assert config == original
    extended = Experiment(
        tmp_path, {"training": group}, expand={"seed": [1, 2, 3, 4]}
    )
    assert len(extended.runs) == 12
    for name, spec in initial.runs.items():
        assert extended.runs[name] == spec


@pytest.mark.parametrize("seeds", [[], [1, 1], [-1], [True]])
def test_experiment_rejects_invalid_expansion(seeds):
    with pytest.raises(ValueError):
        RunGroup(TrainRun, {"one": {}}).expand("training", {"seed": seeds})


def test_compact_experiment_cli_writes_expanded_manifest_and_analysis(
    tmp_path: Path,
) -> None:
    config = json.loads((EXAMPLES / "experiment.json").read_text())
    group = config["groups"]["training"]
    group["variants"] = {"small": group["variants"]["mlp-small"]}
    config["expand"]["seed"] = [1]
    config["comparisons"] = {}
    common = group["common"]
    common["data"]["dataset"]["kwargs"]["num_samples"] = 12
    common["reporter"]["kwargs"].update(tensorboard=False)
    common.update(max_epochs=1, trace_graph=False)
    config["summary"].update(plots=False, resamples=10)
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "experiment"

    result = experiment.run_from_json(
        parameters_file=str(path),
        output=output,
        quiet=True,
    )

    assert len(result["completed"]) == 1
    assert result["failures"] == {}
    assert result["summary"]["rows"]
    manifest = json.loads((output / "experiment.json").read_text())
    (spec,) = manifest["runs"].values()
    assert spec["name"] == "training/small-1"
    assert spec["variant"] == "training/small"
    assert spec["run_group"] == "training"
    assert spec["seed"] == 1
    assert list(output.glob("runs/*/attempt-*/state.pt"))
    assert (output / "analysis" / "summary.json").is_file()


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
    rows = result["summary"]["rows"]
    assert len(rows) == 2
    assert {row["mean"] for row in rows} == {3.0, 5.0}
    assert all(row["seeds"] == [1, 2] for row in rows)
    manifest = json.loads((tmp_path / "grid" / "experiment.json").read_text())
    assert {s["factors"]["value"] for s in manifest["runs"].values()} == {3, 5}
    assert all(s["label"] == "inherited" for s in manifest["runs"].values())
