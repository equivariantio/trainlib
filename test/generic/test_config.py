"""Run configuration inheritance and explicit replacement."""

from copy import deepcopy

from trainlib.run import Run
from trainlib.run_group import RunGroup
from trainlib.utils.config import merge_config


def test_merge_inherits_mappings_but_replaces_lists_and_null() -> None:
    base = {
        "model": {"name": "mlp", "kwargs": {"widths": [8, 8], "bias": True}}
    }
    override = {"model": {"kwargs": {"widths": [32], "bias": None}}}
    original = deepcopy((base, override))
    merged = merge_config(base, override)
    assert merged == {
        "model": {"name": "mlp", "kwargs": {"widths": [32], "bias": None}}
    }
    merged["model"]["kwargs"]["widths"].append(64)
    assert (base, override) == original


def test_replacement_clears_and_resolves_without_inheritance() -> None:
    base = {"a": {"old": 1}, "b": {"old": 2}}
    assert merge_config(base, {"a": {}}) == base
    assert merge_config(base, {"a": {"$replace": {}}}) == {
        "a": {},
        "b": {"old": 2},
    }
    assert merge_config(
        base, {"$replace": {"items": [{"$replace": [1]}]}}
    ) == {"items": [[1]]}
    assert merge_config({}, {"a": {"$replace": None}}) == {"a": None}
    literal = {"$replace": 1, "other": 2}
    assert merge_config({}, literal) == literal


def test_seed_expansion_preserves_replacement_until_common_merge() -> None:
    class ExampleRun(Run):
        def execute(self, directory, **kwargs):
            raise NotImplementedError

    variants = {"small": {"model": {"$replace": {"name": "new"}}}}
    common = {"model": {"name": "old", "kwargs": {"old_only": True}}}
    runs = RunGroup(ExampleRun, variants, common=common).expand(
        "example", {"seed": [1, 2]}
    )
    assert runs[0].config["model"] == {"name": "new"}
    runs[0].config["model"]["name"] = "changed"
    assert runs[1].config["model"]["name"] == "new"
    assert variants["small"]["model"]["$replace"]["name"] == "new"


def test_none_directive_replaces_inherited_values() -> None:
    import pytest

    assert merge_config(
        {"measure": {"name": "example"}},
        {
            "measure": {"$none": True},
        },
    ) == {"measure": None}
    assert merge_config({}, {"x": {"$replace": {"$none": True}}}) == {
        "x": None
    }
    assert merge_config({"x": {"$none": True}}, {"x": {}}) == {"x": {}}
    assert merge_config({}, {"$none": True, "literal": 1}) == {
        "$none": True,
        "literal": 1,
    }
    for value in (False, None, 1, "true"):
        with pytest.raises(ValueError, match="requires true"):
            merge_config({}, {"$none": value})


def test_toml_and_json_examples_match() -> None:
    from pathlib import Path

    from trainlib.cli.config import read_parameters
    from trainlib.cli.experiment import resolve_config

    directory = Path(__file__).resolve().parents[2] / "example" / "cli"
    for name in (
        "run",
        "experiment",
        "factored.experiment",
        "expanded.experiment",
    ):
        json_config = read_parameters(
            parameters_file=str(directory / f"{name}.json")
        )
        toml_config = read_parameters(
            parameters_file=str(directory / f"{name}.toml")
        )
        assert resolve_config(
            json_config, base_dir=directory
        ) == resolve_config(toml_config, base_dir=directory)


def test_observation_inputs_are_copied_into_each_run():
    class ExampleRun(Run):
        def execute(self, directory, **kwargs):
            raise NotImplementedError

    observations = {"count": 12}
    group = RunGroup(
        ExampleRun, {"normal": {}, "larger": {"observations": {"count": 24}}}
    )
    first, second = group.expand(
        "example", {"seed": [1]}, observations=observations
    )
    assert first.config["observations"] == {"count": 12}
    assert second.config["observations"] == {"count": 24}
    first.config["observations"]["count"] = 0
    assert observations == {"count": 12}
