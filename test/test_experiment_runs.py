"""Shared orchestration does not require a training configuration."""

import random
from pathlib import Path

import pytest

from trainlib.run import Run, RunStore, RunConfig
from trainlib.record import RecordIndex
from trainlib.run_group import RunGroup
from trainlib.experiment import Experiment


class ValueConfig(RunConfig, total=False):
    value: float


class ValueRun(Run[ValueConfig]):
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


def test_common_merge_is_resolved_before_build_and_persistence(tmp_path):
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


def test_group_seed_override_and_invalid_seed(tmp_path):
    experiment = Experiment(
        tmp_path,
        {
            "values": RunGroup(
                ValueRun, common={"value": 1}, expand={"seed": [9]}
            )
        },
        expand={"seed": [1, 2]},
    )
    assert list(experiment.runs) == ["values/default-9"]
    with pytest.raises(ValueError, match="seeds"):
        RunGroup(ValueRun, expand={"seed": [True]}).expand(
            "values", {"seed": [0]}
        )


def test_base_requires_execution():
    with pytest.raises(TypeError):
        Run({})


@pytest.mark.parametrize(
    "artifact",
    ["config.json", "result.json", "records.json"],
)
def test_completed_run_requires_core_artifacts(
    tmp_path: Path,
    artifact: str,
) -> None:
    store = RunStore(tmp_path / "runs")
    spec = {"name": "one", "seed": 0}
    with store.session([spec]), store.attempt(spec) as directory:
        store.save(directory, RecordIndex(), {"test": {"value": 1.0}})

    (directory / artifact).unlink()

    with pytest.raises(FileNotFoundError, match="Missing run artifact"):
        store.result(spec)
