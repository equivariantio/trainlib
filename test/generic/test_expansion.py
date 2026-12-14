"""Generic expansion preserves identities, replication, and config semantics."""

from copy import deepcopy

import pytest

from trainlib.run import Run
from trainlib.run_group import RunGroup
from trainlib.experiment import Experiment
from trainlib.utils.config import expansion_axes, expansion_choices


class ExampleRun(Run):
    def seed_backend(self, seed: int) -> None:
        pass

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


def test_expansion_names_survive_axis_key_reordering_and_appended_choices():
    def configs(axes):
        return {
            r.config["name"]: r.config
            for r in RunGroup(ExampleRun, expand=axes).expand("grid")
        }

    initial = configs({"x": [1, 2], "seed": [3, 4]})
    extended = configs({"seed": [4, 3, 5], "x": [1, 2, 6]})
    assert all(extended[name] == spec for name, spec in initial.items())
    assert set(initial) == {
        "grid/expand-0-3",
        "grid/expand-0-4",
        "grid/expand-1-3",
        "grid/expand-1-4",
    }


def test_expansion_names_use_sorted_nonseed_coordinates():
    runs = RunGroup(
        ExampleRun,
        expand={"z": ["first", "second"], "a": [[8], [16, 16]]},
    ).expand("grid", {"seed": [7, 11]})
    expected = {
        f"grid/expand-{a}-{z}-{seed}"
        for a in range(2)
        for z in range(2)
        for seed in [7, 11]
    }
    assert {r.config["name"] for r in runs} == expected
    assert runs[0].config["factors"] == {"a": [8], "seed": 7, "z": "first"}


def test_named_variants_keep_their_labels_when_expanded():
    named = RunGroup(ExampleRun, {"small": {}, "default": {}})
    assert {
        r.config["name"] for r in named.expand("models", {"seed": [7]})
    } == {"models/small-7", "models/default-7"}
    runs = named.expand("models", {"seed": [7], "x": [False, 0, "0"]})
    assert {r.config["name"] for r in runs} == {
        f"models/{variant}-expand-{choice}-7"
        for variant in ["small", "default"]
        for choice in range(3)
    }


def test_reordered_choices_change_the_coordinates_but_not_saved_values():
    initial = RunGroup(ExampleRun, expand={"x": [1, 2]}).expand("grid")
    reordered = RunGroup(ExampleRun, expand={"x": [2, 1]}).expand("grid")
    assert initial[0].config["name"] == reordered[0].config["name"]
    assert initial[0].config["factors"]["x"] == 1
    assert reordered[0].config["factors"]["x"] == 2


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


def test_experiment_common_and_domain_defaults_follow_specificity(
    tmp_path, monkeypatch
):
    from domainlib.environment import Environment
    from domainlib.environments import environment_map

    class Setting(Environment):
        def __init__(self, **kwargs):
            pass

    monkeypatch.setitem(environment_map, "test_common_setting", Setting)
    domain = {
        "environment": {
            "name": "test_common_setting",
            "kwargs": {"shared": 1, "winner": 0},
        }
    }
    observations = {"num_samples": 10, "split": {"train": 0.6, "val": 0.4}}
    common = {
        "environment": {"kwargs": {"winner": 1, "global": 2}},
        "observations": {"num_samples": 20},
        "model": {"keep": True, "width": 1},
    }
    group_common = {
        "environment": {"kwargs": {"winner": 2}},
        "observations": {"num_samples": 30},
        "model": {"width": 2},
    }
    original = deepcopy((domain, observations, common, group_common))
    named = RunGroup(
        ExampleRun,
        {
            "plain": {},
            "specific": {
                "environment": {"kwargs": {"winner": 3}},
                "observations": {"num_samples": 40},
                "model": {"width": 3},
            },
        },
        common=group_common,
    )
    grid = RunGroup(
        ExampleRun, common=group_common, expand={"model.width": [4, 5]}
    )
    experiment = Experiment(
        tmp_path,
        {"named": named, "grid": grid},
        run_common=common,
        domain=domain,
        observations=observations,
        expand={"seed": [7]},
    )
    plain = experiment.runs["named/plain-7"]
    specific = experiment.runs["named/specific-7"]
    assert plain["environment"]["kwargs"] == {
        "shared": 1,
        "winner": 2,
        "global": 2,
    }
    assert specific["environment"]["kwargs"]["winner"] == 3
    assert plain["observations"]["num_samples"] == 30
    assert specific["observations"]["num_samples"] == 40
    assert plain["observations"]["split"] == observations["split"]
    assert plain["model"] == {"keep": True, "width": 2}
    assert specific["model"]["width"] == 3
    assert {
        r.config["model"]["width"] for r in experiment.group_runs["grid"]
    } == {4, 5}
    assert (domain, observations, common, group_common) == original
    plain["environment"]["kwargs"]["global"] = 99
    assert specific["environment"]["kwargs"]["global"] == 2
    assert experiment.run_common["environment"]["kwargs"]["global"] == 2
    assert named.common == group_common


def test_group_common_replaces_inherited_fields_without_mutation():
    inherited = {
        "observations": {"count": 10, "split": {"test": 1}},
        "optional": {"enabled": True},
    }
    group = RunGroup(
        ExampleRun,
        common={
            "observations": {"$replace": {"count": 20}},
            "optional": {"$none": True},
        },
    )
    (run,) = group.expand("group", common=inherited)
    assert run.config["observations"] == {"count": 20}
    assert run.config["optional"] is None
    assert inherited["observations"]["split"] == {"test": 1}


@pytest.mark.parametrize("common", [[], "invalid", 1])
def test_invalid_experiment_common_rejected(tmp_path, common):
    with pytest.raises(TypeError, match="common"):
        Experiment(tmp_path, {"one": RunGroup(ExampleRun)}, run_common=common)
