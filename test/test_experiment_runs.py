"""Shared orchestration does not require a training configuration."""

import random
from pathlib import Path

import pytest

from trainlib.run import Run, RunStore
from trainlib.record import RecordIndex
from trainlib.experiment import Experiment


class ValueRun(Run, total=False):
    value: float


class ValueExperiment(Experiment[ValueRun]):
    def _execute(self, spec, directory, *, progress, console, output) -> None:
        self.runstore.save(
            directory,
            RecordIndex(),
            {"test": {"value": spec["value"], "draw": random.random()}},
        )


def test_common_merge_is_resolved_before_build_and_persistence(
    tmp_path,
) -> None:
    def build(run):
        assert run["settings"] == {"width": 8, "enabled": True}
        return {**run, "settings": {"$replace": {"width": 16}}}

    experiment = ValueExperiment(
        tmp_path / "runs",
        {"first": {"value": 1.0, "settings": {"width": 8}}},
        common={"settings": {"width": 4, "enabled": True}},
        build=build,
    )
    assert experiment.runs["first"]["settings"] == {"width": 16}


def test_non_training_run_and_resume(tmp_path) -> None:
    experiment = ValueExperiment(
        tmp_path / "runs",
        {"first": {"value": 2.0}, "second": {"value": 3.0}},
        common={"seed": 7},
    )

    result = experiment.run(analyze=False, progress=False, console=False)
    assert len(result["completed"]) == 2

    first = experiment.runstore.result(experiment.runs["first"])
    second = experiment.runstore.result(experiment.runs["second"])
    assert first["test"]["draw"] == second["test"]["draw"]

    attempt = experiment.runstore.attempt_directory(experiment.runs["first"])
    experiment.run(resume=True, analyze=False, progress=False, console=False)
    assert (
        experiment.runstore.attempt_directory(experiment.runs["first"])
        == attempt
    )


def test_base_requires_execution(tmp_path) -> None:
    with pytest.raises(TypeError):
        Experiment(tmp_path, {"run": {}})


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
