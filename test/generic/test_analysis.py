"""Independent subtasks and checkpoint masks retain the seed as sampling unit."""

from copy import deepcopy

import pytest

from trainlib.run import Run
from trainlib.record import RecordIndex
from trainlib.run_group import RunGroup
from trainlib.experiment import Experiment
from trainlib.execution.run import write_progress
from trainlib.utils.analysis import (
    rollup_specs,
    ablation_summary,
    checkpoint_trials,
    trial_observations,
)
from trainlib.utils.statistics import summarize


def trials():
    specs, results = [], {}
    for seed, values in enumerate(((1.0, 9.0), (3.0, 7.0))):
        for task, value in zip(("first", "second"), values, strict=True):
            name = f"adapters/{task}-{seed}"
            specs.append(
                {
                    "name": name,
                    "variant": name,
                    "base_variant": "workspace",
                    "run_group": "adapters",
                    "seed": seed,
                    "factors": {"seed": seed, "observations.subtask": task},
                    "views": {
                        "full": {},
                        "no_experts": {"enabled_experts": []},
                    },
                }
            )
            results[name] = {
                "test": {"training_loss": 100.0},
                "test/full": {"rmse": value},
                "test/no_experts": {"rmse": value + 2 * seed + 1},
            }
    return specs, results


def test_overall_is_macro_metric_with_one_observation_per_seed():
    specs, results = trials()
    original = deepcopy(specs)
    rolled = rollup_specs(specs, "observations.subtask")
    core, _, _ = checkpoint_trials(rolled, results, "full")
    rows, missing = trial_observations(
        core, factor="observations.subtask", groups=["test"], metrics=["rmse"]
    )
    summary = summarize(rows, resamples=20)
    overall = next(r for r in summary["rows"] if r["scope"] == "test/overall")
    assert overall["variant"] == "adapters/workspace"
    assert overall["values"] == [5.0, 5.0]
    assert overall["n_seeds"] == 2
    assert overall["mean"] == 5.0  # Not sqrt(mean(subtask RMSE ** 2)).
    assert overall["std"] == 0.0
    assert not missing
    assert specs == original


def test_checkpoint_deltas_are_paired_after_macro_averaging():
    specs, results = trials()
    rolled = rollup_specs(specs, "observations.subtask")
    _, masked, references = checkpoint_trials(rolled, results, "full")
    rows, _ = trial_observations(
        masked,
        factor="observations.subtask",
        groups=["test"],
        metrics=["rmse"],
    )
    summary = ablation_summary(summarize(rows, resamples=20), references)
    delta = next(
        r
        for r in summary["rows"]
        if r["variant"] == "adapters/workspace/no_experts"
        and r["scope"] == "test/overall"
        and r["metric"] == "delta/rmse"
    )
    assert delta["values"] == [1.0, 3.0]
    assert delta["mean"] == 2.0
    assert delta["std"] == pytest.approx(2**0.5)


def test_partial_rollup_drops_whole_seed_including_available_subtasks():
    specs, results = trials()
    del results[specs[-1]["name"]]
    core, _, _ = checkpoint_trials(
        rollup_specs(specs, "observations.subtask"), results, "full"
    )
    with pytest.raises(ValueError, match="Incomplete subtask blocks"):
        trial_observations(core, factor="observations.subtask")
    rows, missing = trial_observations(
        core, factor="observations.subtask", allow_partial=True
    )
    assert {row["seed"] for row in rows} == {0}
    assert missing == [
        {"variant": "adapters/workspace", "seed": 1, "subtasks": ["second"]}
    ]


def test_other_expansion_factors_remain_separate_methods():
    specs, _ = trials()
    expanded = []
    for width in (8, 16):
        expanded.extend(
            [
                {
                    **spec,
                    "name": f"{spec['name']}-{width}",
                    "factors": {**spec["factors"], "estimator.width": width},
                }
                for spec in specs
            ]
        )
    rolled = rollup_specs(expanded, "observations.subtask")
    assert {r["variant"] for r in rolled} == {
        "adapters/workspace-expand-0",
        "adapters/workspace-expand-1",
    }

    for width in (8, 16):
        variants = {
            r["variant"]
            for r in rolled
            if r["factors"]["estimator.width"] == width
        }
        assert len(variants) == 1


def test_missing_views_and_duplicate_tasks_are_rejected():
    specs, results = trials()
    del results[specs[0]["name"]]["test/no_experts"]
    with pytest.raises(ValueError, match="No scores for checkpoint view"):
        checkpoint_trials(specs, results, "full")

    spec = rollup_specs(specs, "observations.subtask")[0]
    with pytest.raises(ValueError, match="Duplicate subtask trial"):
        trial_observations(
            [(spec, {}), (spec, {})], factor="observations.subtask"
        )


def test_rollup_rejects_metric_coverage_changes_between_seeds():
    specs, results = trials()
    for spec in specs:
        if spec["seed"] == 1:
            for scope in ("test/full", "test/no_experts"):
                results[spec["name"]][scope] = {"mae": 1.0}

    core, _, _ = checkpoint_trials(
        rollup_specs(specs, "observations.subtask"), results, "full"
    )
    with pytest.raises(ValueError, match="Inconsistent rolled-up metrics"):
        trial_observations(core, factor="observations.subtask")


def test_analysis_keeps_persisted_run_identity_and_filters_logical_methods(
    tmp_path,
):
    class SavedRun(Run):
        def seed_backend(self, seed: int) -> None:
            pass

        def execute(self, *args, **kwargs):
            raise AssertionError("This fixture must not execute models")

    experiment = Experiment(
        tmp_path,
        {"models": RunGroup(SavedRun, {"workspace": {}, "reference": {}})},
        expand={"seed": [0, 10], "observations.subtask": ["first", "second"]},
    )
    with experiment.runstore.session(list(experiment.runs.values())):
        for spec in experiment.runs.values():
            scores = {"test": {"rmse": 1.0, "mae": 0.5}}
            records = RecordIndex()
            with experiment.runstore.attempt(spec) as directory:
                experiment.runstore.save(directory, records, scores)
                write_progress(directory, records, None, None)

    summary = experiment.analyze(
        variants=["models/workspace"],
        groups=["test"],
        metrics=["rmse"],
        rollup={"factor": "observations.subtask"},
        plots=False,
        regenerate_runs=True,
        resamples=10,
    )
    assert {r["variant"] for r in summary["rows"]} == {"models/workspace"}
    assert {r["scope"] for r in summary["rows"]} == {
        "test/first",
        "test/second",
        "test/overall",
    }
    experiment.runstore.verify(experiment.runs.values())
