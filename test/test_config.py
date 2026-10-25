"""Run configuration inheritance and explicit replacement."""

from copy import deepcopy

from trainlib.run import expand_runs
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
    templates = {
        "groups": {"small": {"model": {"$replace": {"name": "new"}}}},
        "seeds": [1, 2],
    }
    expanded = expand_runs(templates)
    common = {"model": {"name": "old", "kwargs": {"old_only": True}}}
    assert merge_config(common, expanded["small-1"])["model"] == {
        "name": "new"
    }
    expanded["small-1"]["model"]["$replace"]["name"] = "changed"
    assert expanded["small-2"]["model"]["$replace"]["name"] == "new"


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

    directory = Path(__file__).parents[1] / "example" / "cli"
    for name in ("run", "experiment"):
        json_config = read_parameters(
            parameters_file=str(directory / f"{name}.json")
        )
        toml_config = read_parameters(
            parameters_file=str(directory / f"{name}.toml")
        )
        assert merge_config({}, json_config) == merge_config({}, toml_config)
