import json
from copy import deepcopy
from pathlib import Path

import pytest

from trainlib.cli import create_parser
from trainlib.cli.config import read_parameters
from trainlib.cli.experiment import prepare_experiment

EXAMPLES = Path(__file__).resolve().parents[2] / "example" / "cli"


def test_example_experiment_expands_named_models_and_keeps_existing_specs(
    tmp_path: Path,
) -> None:
    config = json.loads((EXAMPLES / "experiment.json").read_text())
    original = deepcopy(config)
    initial, _ = prepare_experiment(config, output=tmp_path, base_dir=EXAMPLES)
    assert len(initial.runs) == 9
    assert (
        initial.runs["training/mlp-medium-2"]["variant"]
        == "training/mlp-medium"
    )
    assert config == original
    config["expand"]["seed"].append(4)
    extended, _ = prepare_experiment(
        config, output=tmp_path, base_dir=EXAMPLES
    )
    assert len(extended.runs) == 12
    for name, spec in initial.runs.items():
        assert extended.runs[name] == spec


@pytest.mark.parametrize(
    ("example", "count"),
    [
        ("run", 1),
        ("experiment", 9),
        ("factored.experiment", 12),
        ("expanded.experiment", 12),
    ],
)
def test_example_json_and_toml_produce_the_same_runs(tmp_path, example, count):
    experiments = []
    for format in ("json", "toml"):
        config = read_parameters(
            parameters_file=str(EXAMPLES / f"{example}.{format}")
        )
        experiment, _ = prepare_experiment(
            config, output=tmp_path, base_dir=EXAMPLES
        )
        experiments.append(experiment)

    first, second = experiments
    assert len(first.runs) == count
    assert first.runs == second.runs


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
