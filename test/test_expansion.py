"""Generic expansion preserves identities, replication, and config semantics."""

from copy import deepcopy

import pytest

from trainlib.run import Run
from trainlib.run_group import RunGroup
from trainlib.experiment import Experiment
from trainlib.utils.config import expansion_axes, expansion_choices


class ExampleRun(Run):
    def execute(self, directory, **kwargs):
        raise NotImplementedError


def test_global_local_product_and_independent_list_values(tmp_path):
    axes = {"model.widths": [[8], [16, 16]], "model.fusion": ["sum", "concat"]}
    original = deepcopy(axes)
    group = RunGroup(ExampleRun, common={"model": {"keep": True}}, expand=axes)
    experiment = Experiment(
        tmp_path, {"grid": group}, expand={"seed": [7, 11]}
    )
    specs = list(experiment.runs.values())
    assert len(specs) == 8
    assert len({s["variant"] for s in specs}) == 4
    assert {s["seed"] for s in specs} == {7, 11}
    assert all(s["model"]["keep"] for s in specs)
    assert specs[0]["model"]["widths"] == [8]
    assert specs[0]["factors"]["seed"] == 7
    assert axes == original
    specs[0]["model"]["widths"].append(99)
    assert all(99 not in s["model"]["widths"] for s in specs[1:])


def test_global_axes_apply_to_named_variants_and_local_axes_override():
    named = RunGroup(ExampleRun, {"a": {}, "b": {"x": 9}})
    assert len(named.expand("named", {"seed": [1, 2], "x": [3, 4]})) == 8
    local = RunGroup(ExampleRun, expand={"seed": [9], "x": [8]})
    runs = local.expand("local", {"seed": [1, 2], "x": [3, 4], "y": [5, 6]})
    assert len(runs) == 2
    assert all(r.config["seed"] == 9 and r.config["x"] == 8 for r in runs)
    assert {r.config["y"] for r in runs} == {5, 6}


def test_expansion_names_survive_axis_reordering_and_extension():
    def configs(axes):
        return {
            r.config["name"]: r.config
            for r in RunGroup(ExampleRun, expand=axes).expand("grid")
        }

    initial = configs({"x": [1, 2], "seed": [3, 4]})
    extended = configs({"seed": [4, 3, 5], "x": [2, 1, 6]})
    assert all(extended[name] == spec for name, spec in initial.items())


def test_neither_style_builds_one_default_and_variants_are_exclusive():
    assert (
        RunGroup(ExampleRun).expand("one")[0].config["name"] == "one/default-0"
    )
    with pytest.raises(ValueError, match="variants or expand"):
        RunGroup(ExampleRun, {"a": {}}, expand={})


@pytest.mark.parametrize(
    "axes",
    [
        {"x": []},
        {"x": "abc"},
        {"x": [1, 1]},
        {"seed": [True]},
        {"seed": [-1]},
        {"seed": [2**32]},
        {"x": [float("nan")]},
        {"x": [object()]},
        {"x": [1], "x.y": [2]},
        {"x..y": [1]},
        {"name": ["bad"]},
    ],
)
def test_invalid_axes_rejected(axes):
    with pytest.raises((TypeError, ValueError)):
        expansion_axes(axes)


def test_overlap_after_global_and_local_axes_are_combined():
    with pytest.raises(ValueError, match="Overlapping"):
        RunGroup(ExampleRun, expand={"model.width": [8]}).expand(
            "grid", {"model": [{}]}
        )


def test_axis_replacement_and_builder_see_concrete_values():
    seen = []

    def build(config):
        seen.append(deepcopy(config))
        return {**config, "derived": config["model"]["widths"][0] * 2}

    group = RunGroup(
        ExampleRun,
        common={"model": {"widths": [1, 2]}},
        expand={"model.widths": [[8], [16]]},
        build=build,
    )
    runs = group.expand("grid")
    assert [r.config["derived"] for r in runs] == [16, 32]
    assert [s["model"]["widths"] for s in seen] == [[8], [16]]
    assert list(expansion_choices({})) == [{}]
