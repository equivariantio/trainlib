"""Shared orchestration does not require a training configuration."""

import random
from pathlib import Path

import pytest

from trainlib.run import Run, RunStore, RunConfig
from trainlib.record import RecordIndex
from trainlib.run_group import RunGroup
from trainlib.experiment import Experiment
from trainlib.execution.run import write_progress


class ValueConfig(RunConfig, total=False):
    value: float


class ValueRun(Run[ValueConfig]):
    def seed_backend(self, seed: int) -> None:
        pass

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
        return RecordIndex(), {
            "test": {"value": self.config["value"], "draw": random.random()}
        }


class OffsetRun(ValueRun):
    def execute(self, directory, **kwargs):
        records, scores = super().execute(directory, **kwargs)
        scores["test"]["value"] += 10
        return records, scores


def test_common_is_merged_before_build_and_builder_can_replace_it(tmp_path):
    def build(run):
        assert run["settings"] == {"width": 8, "enabled": True}
        return {**run, "settings": {"$replace": {"width": 16}}}

    group = RunGroup(
        ValueRun,
        {"first": {"value": 1.0, "settings": {"width": 8}}},
        common={"settings": {"width": 4, "enabled": True}},
        build=build,
    )
    experiment = Experiment(tmp_path, {"values": group})
    assert experiment.runs["values/first-0"]["settings"] == {"width": 16}


def test_mixed_execution_types_share_seeded_session_and_resume(tmp_path):
    experiment = Experiment(
        tmp_path / "runs",
        {
            "plain": RunGroup(ValueRun, {"first": {"value": 2.0}}),
            "offset": RunGroup(OffsetRun, {"first": {"value": 3.0}}),
        },
        expand={"seed": [7]},
    )
    result = experiment.run(analyze=False, progress=False, console=False)
    assert len(result["completed"]) == 2
    first = experiment.runstore.result(experiment.runs["plain/first-7"])
    second = experiment.runstore.result(experiment.runs["offset/first-7"])
    assert first["test"]["draw"] == second["test"]["draw"]
    assert first["test"]["value"] == 2
    assert second["test"]["value"] == 13
    summary = experiment.analyze(plots=False, resamples=10)
    assert {row["variant"] for row in summary["rows"]} == {
        "plain/first",
        "offset/first",
    }
    spec = experiment.runs["plain/first-7"]
    attempt = experiment.runstore.attempt_directory(spec)
    experiment.run(resume=True, analyze=False, progress=False, console=False)
    assert experiment.runstore.attempt_directory(spec) == attempt


def test_run_store_checks_expected_specs_before_filtering(tmp_path):
    store = RunStore(tmp_path)
    first = {"name": "first-1", "variant": "first", "seed": 1}
    second = {"name": "second-2", "variant": "second", "seed": 2}
    with store.session([first, second]):
        pass

    assert store.select(variants=["first"], verify=[first, second]) == [first]
    changed = {**second, "seed": 3}
    with pytest.raises(
        ValueError, match="not registered with this configuration"
    ):
        store.select(variants=["first"], verify=[first, changed])


def test_partial_analysis_uses_only_completed_attempts(tmp_path):
    experiment = Experiment(
        tmp_path,
        {
            name: RunGroup(ValueRun, common={"value": 1.0})
            for name in ("ready", "failed", "pending")
        },
    )
    store = experiment.runstore
    ready = experiment.runs["ready/default-0"]
    failed = experiment.runs["failed/default-0"]
    pending = experiment.runs["pending/default-0"]
    records = RecordIndex()
    with store.session([ready, failed, pending]):
        with store.attempt(ready) as attempt:
            store.save(attempt, records, {"test": {"value": 1.0}})
            write_progress(attempt, records, None, None)
        with pytest.raises(RuntimeError, match="failed after saving scores"):
            with store.attempt(failed) as attempt:
                store.save(attempt, records, {"test": {"value": 99.0}})
                write_progress(attempt, records, None, None)
                raise RuntimeError("failed after saving scores")

    options = dict(plots=False, progress=False, regenerate_runs=False)
    with pytest.raises(ValueError, match="Incomplete runs"):
        experiment.analyze(**options)

    summary = experiment.analyze(allow_partial=True, **options)
    assert set(summary["missing_runs"]) == {
        store.run_key(failed),
        store.run_key(pending),
    }
    filtered = experiment.analyze(run_groups=["ready"], **options)
    assert summary["rows"] == filtered["rows"]
    (row,) = summary["rows"]
    assert row["variant"] == ready["variant"] and row["mean"] == 1.0
    assert not filtered["missing_runs"]


def test_resume_retains_pending_specs_and_completed_attempts(tmp_path):
    store = RunStore(tmp_path)
    first = {"name": "trial-1", "seed": 1}
    second = {"name": "trial-2", "seed": 2}
    scores = {"test": {"value": 1.0}}
    records = RecordIndex()
    with store.session([first, second]), store.attempt(first) as attempt:
        store.save(attempt, records, scores)
        write_progress(attempt, records, None, None)

    with pytest.raises(ValueError, match="retain all existing runs unchanged"):
        with store.session([first], resume=True):
            pytest.fail("Resume accepted a config that dropped a pending run")
    assert store.select() == [first, second]

    third = {"name": "trial-3", "seed": 3}
    with store.session([first, second, third], resume=True):
        assert store.select() == [first, second, third]
        assert store.attempt_directory(first) == attempt
        assert store.result(first) == scores
        assert store.result(third) is None


@pytest.mark.parametrize(
    "artifact",
    ["config.json", "result.json", "records.json", "progress.json"],
)
def test_completed_run_requires_core_artifacts(
    tmp_path: Path,
    artifact: str,
) -> None:
    store = RunStore(tmp_path / "runs")
    spec = {"name": "one", "seed": 0}
    records = RecordIndex()
    with store.session([spec]), store.attempt(spec) as directory:
        store.save(directory, records, {"test": {"value": 1.0}})
        write_progress(directory, records, None, None)

    (directory / artifact).unlink()

    with pytest.raises(FileNotFoundError, match="Missing run artifact"):
        store.result(spec)
