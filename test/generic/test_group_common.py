"""Experiment defaults configure groups without leaking into Run fields."""

from copy import deepcopy

import pytest

from trainlib.run import Run
from trainlib.runs import run_map
from trainlib.record import RecordIndex
from trainlib.utils.config import merge_config
from trainlib.cli.experiment import run, resolve_config, prepare_experiment


def test_group_defaults_follow_file_resolution_and_preserve_run_directives(
    tmp_path,
):
    (tmp_path / "group.toml").write_text(
        '[common.model]\nwidth = 8\n[variants.clear.model."$replace"]\n'
    )
    config = {
        "group_common": {
            "run": "train",
            "common": {"model": {"width": 4, "enabled": True}},
            "execution": {
                "name": "multiprocessing",
                "kwargs": {"max_workers": 4},
            },
        },
        "groups": {
            "a": {
                "file": "group.toml",
                "execution": {"$replace": {"name": "serial"}},
            }
        },
    }
    original = deepcopy(config)
    resolved = resolve_config(config, base_dir=tmp_path)
    group = resolved["groups"]["a"]
    assert group["run"] == "train"
    assert merge_config(None, group["execution"]) == {"name": "serial"}
    assert resolve_config(resolved)["groups"] == resolved["groups"]
    assert group["common"]["model"] == {"width": 8, "enabled": True}
    assert group["variants"]["clear"]["model"] == {"$replace": {}}
    assert (
        merge_config(group["common"], group["variants"]["clear"])["model"]
        == {}
    )
    assert config == original


def test_run_and_group_defaults_are_explicit_experiment_fields():
    config = {
        "domain": {"environment": {"name": "example"}},
        "run_common": {"value": 2},
        "group_common": {
            "run": "example",
            "common": {"width": 4, "depth": 3},
        },
        "groups": {"a": {"common": {"width": 8}}},
    }
    resolved = resolve_config(config)
    assert resolved["run_common"] == {"value": 2}
    assert resolved["groups"]["a"] == {
        "run": "example",
        "common": {"width": 8, "depth": 3},
    }


def test_group_and_run_defaults_reach_different_construction_scopes(
    tmp_path, monkeypatch
):
    class Evaluation(Run):
        def execute(self, directory, **kwargs):
            return RecordIndex(), {"test": {"score": self.config["value"]}}

    monkeypatch.setitem(run_map, "test_group_defaults", Evaluation)
    result = run(
        {
            "output": str(tmp_path),
            "expand": {"seed": [7]},
            "run_common": {"value": 1, "settings": {"a": 1}},
            "group_common": {
                "run": "test_group_defaults",
                "execution": {"name": "serial"},
                "common": {"settings": {"b": 2}},
            },
            "groups": {
                "first": {},
                "second": {"common": {"value": 3}},
            },
            "summary": {"plots": False, "resamples": 10},
        },
        quiet=True,
    )
    assert len(result["completed"]) == 2
    import json

    specs = json.loads((tmp_path / "experiment.json").read_text())[
        "runs"
    ].values()
    assert {s["value"] for s in specs} == {1, 3}
    assert all(s["settings"] == {"a": 1, "b": 2} for s in specs)
    assert all("execution" not in s and "group_common" not in s for s in specs)


@pytest.mark.parametrize("defaults", [[], {"unsupported": True}])
def test_invalid_group_common_rejected(defaults):
    with pytest.raises(ValueError, match="group_common"):
        resolve_config({"group_common": defaults, "groups": {"a": {}}})


def test_old_experiment_common_is_rejected():
    with pytest.raises(ValueError, match="Unknown experiment fields"):
        resolve_config({"common": {}, "groups": {"a": {}}})


@pytest.mark.parametrize("source", ["group_common", "file"])
def test_inherited_variants_conflict_with_group_expansion(tmp_path, source):
    group = {"run": "train", "expand": {"value": [1, 2]}}
    config = {"groups": {"a": group}}
    if source == "file":
        (tmp_path / "base.toml").write_text("[variants.named]\n")
        group["file"] = "base.toml"
    else:
        config["group_common"] = {"variants": {"named": {}}}

    with pytest.raises(ValueError, match="variants or expand"):
        prepare_experiment(config, output=tmp_path / "runs", base_dir=tmp_path)
