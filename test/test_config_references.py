"""Factored experiment inputs remain portable and configuration-only."""

import json
from copy import deepcopy

import pytest

from trainlib.cli.config import read_reference, read_parameters
from trainlib.cli.experiment import run_from_json, resolve_config


def test_references_resolve_relative_to_containing_files(
    tmp_path, monkeypatch
):
    configs = tmp_path / "configs"
    nested = configs / "groups"
    nested.mkdir(parents=True)
    (nested / "alias.json").write_text('{"file": "train.toml"}')
    (nested / "train.toml").write_text(
        'run = "train"\n[common.options]\n"$replace" = {}\n'
    )
    (configs / "domain.json").write_text('{"environment": {"name": "sphere"}}')
    path = configs / "experiment.toml"
    path.write_text(
        '[domain]\nfile = "domain.json"\n'
        '[groups.a]\nfile = "groups/alias.json"\n'
        '[groups.b]\nrun = "train"\n'
        "[observations]\ncount = 12\n"
    )
    monkeypatch.chdir(tmp_path)
    config = read_parameters(parameters_file=str(path))
    original = deepcopy(config)
    resolved = resolve_config(config, base_dir=path.parent)
    assert resolved["domain"]["environment"]["name"] == "sphere"
    assert resolved["groups"]["a"]["common"]["options"] == {"$replace": {}}
    assert resolved["groups"]["b"] == {"run": "train"}
    assert resolved["observations"]["count"] == 12
    assert config == original


def test_invalid_and_cyclic_references_fail(tmp_path):
    (tmp_path / "a.json").write_text('{"file": "b.toml"}')
    (tmp_path / "b.toml").write_text('file = "a.json"\n')
    with pytest.raises(ValueError, match="cycle"):
        read_reference({"file": "a.json"}, tmp_path)
    with pytest.raises(ValueError, match="Cannot read"):
        read_reference({"file": "absent.json"}, tmp_path)
    for reference in (
        {"file": ""},
        {"file": 1},
    ):
        with pytest.raises(ValueError, match="requires a nonempty 'file'"):
            read_reference(reference, tmp_path)


def test_cli_persists_environment_inputs_independently_of_source_files(
    tmp_path,
    monkeypatch,
):
    from domainlib.environment import Environment
    from domainlib.environments import environment_map

    from trainlib.run import Run
    from trainlib.runs import run_map
    from trainlib.record import RecordIndex

    class Setting(Environment):
        def __init__(self, value):
            self.value = value

    monkeypatch.setitem(environment_map, "test_setting", Setting)

    class Evaluation(Run):
        def execute(self, directory, **kwargs):
            return RecordIndex(), {
                "test": {"score": kwargs["environment"].value}
            }

    monkeypatch.setitem(run_map, "test_evaluation", Evaluation)
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "domain.json").write_text(
        '{"environment": {"name": "test_setting", "kwargs": {"value": 3.0}}}'
    )
    (configs / "group.toml").write_text('run = "test_evaluation"\n')
    path = configs / "experiment.toml"
    path.write_text(
        'expand.seed = [7]\n[groups.eval]\nfile = "group.toml"\n'
        '[domain]\nfile = "domain.json"\n'
        "[summary]\nplots = false\nresamples = 10\n"
    )
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "output"
    result = run_from_json(
        parameters_file=str(path), output=output, quiet=True
    )
    assert len(result["completed"]) == 1
    (saved,) = output.glob("runs/*/attempt-*/config.json")
    spec = json.loads(saved.read_text())
    assert spec["environment"]["kwargs"]["value"] == 3.0
    assert spec["seed"] == 7
    (configs / "domain.json").unlink()
    assert Evaluation(spec).config == spec


def test_file_overrides_preserve_deferred_run_directives(tmp_path):
    (tmp_path / "base.json").write_text(
        json.dumps(
            {
                "run": "train",
                "common": {"options": {"width": 8, "depth": 2}},
                "variants": {"a": {"options": {"$replace": {"width": 4}}}},
            }
        )
    )
    (tmp_path / "derived.toml").write_text(
        'file = "base.json"\n[common.options]\nwidth = 16\n'
    )
    value = read_reference(
        {"file": "derived.toml", "common": {"options": {"depth": 3}}}, tmp_path
    )
    assert value["common"]["options"] == {"width": 16, "depth": 3}
    assert value["variants"]["a"]["options"] == {"$replace": {"width": 4}}
    from trainlib.utils.config import merge_config

    assert merge_config(value["common"], value["variants"]["a"])[
        "options"
    ] == {"width": 4}


def test_domain_metadata_does_not_supply_experiment_defaults():
    config = {
        "groups": {"a": {"run": "train"}},
        "domain": {
            "environment": {"name": "sphere"},
            "experiment": {
                "observations": {"num_samples": 96},
                "run_common": {"device": "cpu"},
                "group_common": {"execution": {"name": "multiprocessing"}},
                "summary": {"groups": ["test"]},
            },
        },
        "observations": {"num_samples": 64},
        "run_common": {"summarize_every": 10},
    }
    original = deepcopy(config)
    resolved = resolve_config(config)
    assert resolved["observations"] == {"num_samples": 64}
    assert resolved["run_common"] == {"summarize_every": 10}
    assert "summary" not in resolved
    assert "group_common" not in resolved
    assert resolved["groups"]["a"] == {"run": "train"}
    assert config == original


def test_file_overlay_cycle_is_detected(tmp_path):
    (tmp_path / "a.toml").write_text('file = "b.toml"\n[common]\nx = 1\n')
    (tmp_path / "b.toml").write_text('file = "a.toml"\n[common]\ny = 2\n')
    with pytest.raises(ValueError, match="cycle"):
        read_reference({"file": "a.toml"}, tmp_path)


def test_inherited_variants_conflict_with_group_expansion(tmp_path):
    from trainlib.run import Run
    from trainlib.run_group import RunGroup

    class ExampleRun(Run):
        def execute(self, directory, **kwargs):
            raise NotImplementedError

    (tmp_path / "base.toml").write_text("[variants.a]\n")
    resolved = read_reference(
        {"file": "base.toml", "expand": {"x": [1, 2]}}, tmp_path
    )
    with pytest.raises(ValueError, match="variants or expand"):
        RunGroup(ExampleRun, resolved["variants"], expand=resolved["expand"])
