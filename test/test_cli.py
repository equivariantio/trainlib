import json
from copy import deepcopy
from pathlib import Path

import pytest

from trainlib.cli import train, experiment, create_parser
from trainlib.run import expand_runs
from trainlib.trainer import Trainer
from trainlib.cli.experiment import ExperimentConfig
from trainlib.experiments.train import TrainExperiment

EXAMPLES = Path(__file__).resolve().parents[1] / "example" / "cli"


def test_cli_dispatches_non_training_experiment(tmp_path, monkeypatch):
    from trainlib.run import Run
    from trainlib.record import RecordIndex
    from trainlib.experiment import Experiment
    from trainlib.experiments import experiment_map

    class Evaluation(Experiment[Run]):
        def _execute(self, spec, directory, *, progress, console, output):
            self.runstore.save(
                directory, RecordIndex(), {"test": {"score": 1.0}}
            )

    monkeypatch.setitem(experiment_map, "test_evaluation", Evaluation)
    result = experiment.run(
        {
            "experiment": "test_evaluation",
            "output": str(tmp_path / "eval"),
            "groups": {"raw": {}},
            "seeds": [7],
            "summary": {"plots": False, "resamples": 10},
        },
        quiet=True,
    )
    assert len(result["completed"]) == 1
    assert "summary" in result


def test_single_run_cli_loads_and_trains_without_experiment(
    tmp_path: Path,
) -> None:
    config = json.loads((EXAMPLES / "run.json").read_text())
    config["data"]["dataset"]["kwargs"]["num_samples"] = 12
    config["estimator"]["kwargs"]["verbose"] = False
    config["reporter"]["kwargs"].update(
        progress=False,
        console=False,
        tensorboard=False,
    )
    config.update(max_epochs=1, chkpt_every=1)
    path = tmp_path / "train.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "single"

    trainer = train.run_from_json(
        parameters_file=str(path),
        load_only=True,
        output=output,
    )
    assert isinstance(trainer, Trainer)
    assert not len(trainer.record_index)
    assert not (output / "checkpoints").exists()

    args = create_parser().parse_args(
        [
            "train",
            "--parameters-file",
            str(path),
            "--output",
            str(output),
        ]
    )
    args.func(args)

    assert (output / "config.json").is_file()
    assert list((output / "checkpoints").rglob("*.pth"))
    assert not (output / "experiment.json").exists()
    assert not (output / "runs").exists()


def test_group_seed_expansion_matches_explicit_runs_and_extends_stably(
    tmp_path: Path,
) -> None:
    config = json.loads((EXAMPLES / "experiment.json").read_text())
    original = deepcopy(config)
    runs = expand_runs(config)
    assert len(runs) == 9
    assert list(runs)[:3] == ["mlp-small-1", "mlp-small-2", "mlp-small-3"]
    assert runs["mlp-medium-2"]["group"] == "mlp-medium"
    assert runs["mlp-medium-2"]["seed"] == 2
    assert config == original

    initial = TrainExperiment(tmp_path, runs, common=config["common"])
    assert expand_runs({"runs": runs}) == runs
    config["seeds"].append(4)
    extended = TrainExperiment(
        tmp_path,
        expand_runs(config),
        common=config["common"],
    )
    assert len(extended.runs) == 12
    for name, spec in initial.runs.items():
        assert extended.runs[name] == spec

    runs["mlp-small-1"]["estimator"]["kwargs"]["hidden_dims"].append(99)
    assert runs["mlp-small-2"]["estimator"]["kwargs"]["hidden_dims"] == [8]
    assert original["groups"] == config["groups"]


@pytest.mark.parametrize(
    "config",
    [
        {"runs": {"one": {}}, "groups": {"one": {}}, "seeds": [1]},
        {"groups": {"one": {}}},
        {"groups": {"one": {}}, "seeds": [1, 1]},
    ],
)
def test_experiment_rejects_ambiguous_or_incomplete_expansion(
    config: ExperimentConfig,
) -> None:
    with pytest.raises(ValueError):
        expand_runs(config)


def test_compact_experiment_cli_writes_expanded_manifest_and_analysis(
    tmp_path: Path,
) -> None:
    config = json.loads((EXAMPLES / "experiment.json").read_text())
    config["groups"] = {"small": config["groups"]["mlp-small"]}
    config["seeds"] = [1]
    config["comparisons"] = {}
    common = config["common"]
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
    assert spec["name"] == "small-1"
    assert spec["group"] == "small"
    assert spec["seed"] == 1
    assert list(output.glob("runs/*/attempt-*/state.pt"))
    assert (output / "analysis" / "summary.json").is_file()
