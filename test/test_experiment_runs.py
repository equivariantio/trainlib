"""Shared orchestration does not require a training configuration."""

import random

import pytest

from trainlib.experiment import Experiment
from trainlib.record import RecordIndex
from trainlib.run import Run


class ValueRun(Run, total=False):
    value: float


class ValueExperiment(Experiment[ValueRun]):
    def _execute(self, spec, directory, *, progress, console):
        self.runstore.save(
            directory, RecordIndex(),
            {"test": {"value": spec["value"], "draw": random.random()}},
        )


def test_non_training_run_and_resume(tmp_path):
    experiment = ValueExperiment(
        tmp_path / "runs", {"first": {"value": 2.0}, "second": {"value": 3.0}},
        common={"seed": 7},
    )
    result = experiment.run(analyze=False, progress=False, console=False)
    assert len(result["completed"]) == 2
    first = experiment.runstore.result(experiment.runs["first"])
    second = experiment.runstore.result(experiment.runs["second"])
    assert first["test"]["draw"] == second["test"]["draw"]
    attempt = experiment.runstore.attempt_directory(experiment.runs["first"])
    experiment.run(resume=True, analyze=False, progress=False, console=False)
    assert experiment.runstore.attempt_directory(experiment.runs["first"]) == attempt


def test_base_requires_execution(tmp_path):
    with pytest.raises(TypeError):
        Experiment(tmp_path, {"run": {}})
