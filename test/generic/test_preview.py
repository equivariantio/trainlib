"""Experiment previews share execution's expansion and preserve run stores."""

import json
from io import StringIO
from copy import deepcopy

import pytest
from rich.console import Console

from trainlib.cli import create_parser
from trainlib.run import Run, RunStore
from trainlib.runs import run_map
from trainlib.experiment import Experiment
from trainlib.cli.preview import preview, print_preview
from trainlib.cli.experiment import prepare_experiment


class PreviewRun(Run):
    def seed_backend(self, seed: int) -> None:
        pass

    def execute(self, directory, **kwargs):
        raise AssertionError("Preview attempted execution")


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setitem(run_map, "preview_run", PreviewRun)
    return {
        "output": str(tmp_path / "output"),
        "expand": {"seed": [1, 2, 3]},
        "run_common": {"options": {"inherited": True}},
        "group_common": {
            "run": "preview_run",
            "execution": {"name": "multiprocessing"},
        },
        "groups": {
            "grid": {"expand": {"options.width": [8, 16]}},
            "references": {
                "execution": {"name": "serial"},
                "expand": {"seed": [7, 11]},
            },
        },
    }


def test_preview_matches_prepared_runs_and_effective_settings(config):
    original = deepcopy(config)
    result = preview(config)
    prepared, _ = prepare_experiment(config)
    assert result["counts"] == {
        "groups": 2,
        "configurations": 3,
        "runs": 8,
    }
    grid = result["groups"]["grid"]
    assert grid["seeds"] == [1, 2, 3]
    assert grid["expand"]["options.width"] == [8, 16]
    assert grid["execution"]["kwargs"]["max_workers"] == 2
    assert grid["execution"]["kwargs"]["threads_per_worker"] == 1
    assert result["groups"]["references"]["seeds"] == [7, 11]
    for name, runs in prepared.group_runs.items():
        assert result["groups"][name]["runs"] == [run.config for run in runs]
    assert config == original


def test_preview_preserves_existing_output_and_avoids_execution(
    config, tmp_path, monkeypatch
):
    def forbidden(*args, **kwargs):
        raise AssertionError("Preview entered an execution or store session")

    monkeypatch.setattr(RunStore, "session", forbidden)
    monkeypatch.setattr(Experiment, "run", forbidden)
    monkeypatch.setattr(Experiment, "analyze", forbidden)
    directory = tmp_path / "output"
    assert preview(config)["counts"]["runs"] == 8
    assert not directory.exists()
    directory.mkdir()
    manifest = directory / "experiment.json"
    manifest.write_text("Existing experiment")
    preview(config)
    assert list(directory.iterdir()) == [manifest]
    assert manifest.read_text() == "Existing experiment"


def test_preview_cli_resolves_toml_file_overlays_and_emits_json(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setitem(run_map, "preview_run", PreviewRun)
    groups = tmp_path / "groups"
    groups.mkdir()
    (groups / "grid.toml").write_text(
        'run = "preview_run"\n[expand]\n"options.width" = [8, 16]\n'
    )
    path = tmp_path / "experiment.toml"
    path.write_text(
        "expand.seed = [3, 5]\n[groups.grid]\n"
        'file = "groups/grid.toml"\nexecution.name = "multiprocessing"\n'
        "execution.kwargs.max_workers = 3\n"
    )
    directory = tmp_path / "override"
    args = create_parser().parse_args(
        [
            "preview",
            "--parameters-file",
            str(path),
            "--output",
            str(directory),
            "--format",
            "json",
        ]
    )
    args.func(args)
    result = json.loads(capsys.readouterr().out)
    assert result["source"] == str(path.resolve())
    assert result["output"] == str(directory.resolve())
    assert result["counts"] == {
        "groups": 1,
        "configurations": 2,
        "runs": 4,
    }
    execution = result["groups"]["grid"]["execution"]
    assert execution["kwargs"]["max_workers"] == 3
    assert len(result["groups"]["grid"]["runs"]) == 4
    assert not directory.exists()


def test_preview_details_are_bounded_and_inline_json_is_supported(
    config, capsys
):
    args = create_parser().parse_args(
        [
            "preview",
            "--parameters-json",
            json.dumps(config),
            "--details",
        ]
    )
    args.func(args)
    output = capsys.readouterr().out
    assert "Inline JSON" in output
    assert "Groups 2 · Configurations 3 · Runs 8" in output
    assert "options.width" in output
    assert "3 more runs" in output
    assert "threads_per_worker" in output
    stream = StringIO()
    print_preview(
        preview(config), details=True, console=Console(file=stream, width=40)
    )
    assert all(len(line) <= 40 for line in stream.getvalue().splitlines())


def test_preview_distinguishes_boolean_and_numeric_axis_choices(config):
    config["groups"]["grid"]["expand"] = {"value": [1, True]}
    result = preview(config)
    choices = result["groups"]["grid"]["expand"]["value"]
    assert json.dumps(choices) == "[1, true]"
    assert result["groups"]["grid"]["configurations"] == 2
