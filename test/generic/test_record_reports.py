"""Derived reports preserve metrics without reopening the raw archive."""

from collections import Counter

import pandas as pd
import pytest

from trainlib.run import Run
from trainlib.record import RecordIndex, ReportIndex, RecordProcessor
from trainlib.channel import Channel
from trainlib.plotter import Plotter
from trainlib.channels import LossChannel, RegressionChannel
from trainlib.plotters import RegressionPlotter
from trainlib.run_group import RunGroup
from trainlib.tabulator import Tabulator
from trainlib.experiment import Experiment
from trainlib.execution.run import write_progress
from trainlib.utils.artifacts import read_json, write_records
from trainlib.channels.regression import RegressionObservation
from trainlib.utils.record_reports import (
    read_record_reports,
    write_record_reports,
)


class NoteChannel(Channel[dict, dict]):
    name = "note"


def records():
    index = RecordIndex()
    for batch, loss in enumerate(((6.0, 3.0), (10.0, 1.0))):
        index.add(
            LossChannel,
            (loss,),
            session="train",
            group="val",
            epoch=5,
            batch=batch,
        )
    for batch, observation in enumerate(
        (
            RegressionObservation(
                target=[[0.0], [2.0]], prediction=[[1.0], [2.0]]
            ),
            RegressionObservation(target=[[4.0]], prediction=[[2.0]]),
        )
    ):
        index.add(
            RegressionChannel,
            observation,
            session="final",
            group="test",
            epoch=2,
            batch=batch,
        )
    index.add(
        NoteChannel,
        {"keep": [1, 2, 3]},
        session="final",
        group="test",
        epoch=2,
    )
    return index


def write_archive(directory):
    index = records()
    path = directory / "records.json"
    write_records(path, index)
    return path, index


def test_report_round_trip_preserves_weighting_codecs_and_history(tmp_path):
    path, original = write_archive(tmp_path)
    archive = path.read_bytes()
    write_record_reports(path, original)
    report = read_record_reports(path, original.channels)

    assert isinstance(report, ReportIndex)
    assert len(report.select(session="train")) == 0
    assert report.epochs == 5 and report.last_session == "final"
    assert report.values(NoteChannel) == ({"keep": [1, 2, 3]},)
    assert report.values(RegressionChannel) == (
        original.values(RegressionChannel)
    )
    assert RecordProcessor(report).sessions == ("train", "final")
    for session in ("train", "final", None):
        expected = RecordProcessor(original).metric_groups(session)
        assert RecordProcessor(report).metric_groups(session) == expected
    assert RecordProcessor(report).scores("final") == (
        RecordProcessor(original).scores("final")
    )
    for session in ("train", "final"):
        actual = Tabulator(record_index=report).tables(session)
        expected = Tabulator(record_index=original).tables(session)
        for group in expected:
            pd.testing.assert_frame_equal(actual[group], expected[group])
    assert path.read_bytes() == archive

    Tabulator(record_index=report).write_run(tmp_path)
    assert (tmp_path / "history.csv").is_file()
    assert (tmp_path / "final.tex").is_file()
    write_progress(tmp_path, report, 12.0, None)
    assert read_json(tmp_path / "progress.json")["epochs"] == 5


def test_reports_backfill_once_and_invalidate_on_archive_changes(
    tmp_path, monkeypatch
):
    from trainlib.utils import record_reports

    path, original = write_archive(tmp_path)
    read = record_reports.read_records
    archives = []

    def counted(path, channels):
        if path.name == "records.json":
            archives.append(path)
        return read(path, channels)

    monkeypatch.setattr(record_reports, "read_records", counted)
    read_record_reports(path, original.channels)
    read_record_reports(path, original.channels)
    assert len(archives) == 1

    original.add(
        LossChannel, ((20.0, 2.0),), session="train", group="val", epoch=8
    )
    write_records(path, original)
    assert read_record_reports(path, original.channels).epochs == 8
    assert len(archives) == 2
    read_record_reports(path, original.channels, refresh=True)
    assert len(archives) == 3


def test_metric_only_reports_do_not_decode_final_observations(
    tmp_path, monkeypatch
):
    from trainlib.utils import record_reports

    path, original = write_archive(tmp_path)
    write_record_reports(path, original)
    monkeypatch.setattr(
        record_reports,
        "read_records",
        lambda *args: pytest.fail("Metric-only reports decoded observations"),
    )
    report = read_record_reports(path, original.channels, include_final=False)
    assert not len(report)
    assert RecordProcessor(report).metric_groups("train") == (
        RecordProcessor(original).metric_groups("train")
    )
    assert RecordProcessor(report).scores("final") == (
        RecordProcessor(original).scores("final")
    )


@pytest.mark.parametrize("name", ["metric-history.json", "final-records.json"])
def test_missing_report_artifacts_rebuild_without_rewriting_archive(
    tmp_path, name
):
    path, original = write_archive(tmp_path)
    write_record_reports(path, original)
    archive = path.read_bytes()
    (tmp_path / name).unlink()
    report = read_record_reports(path, original.channels)
    assert report.epochs == 5
    assert path.read_bytes() == archive
    assert (tmp_path / name).is_file()


def test_empty_report_and_corrupt_history_rebuild(tmp_path):
    path = tmp_path / "records.json"
    write_records(path, RecordIndex())
    report = read_record_reports(path, [])
    assert not len(report)
    assert RecordProcessor(report).metric_groups() == {}
    (tmp_path / "metric-history.json").write_text("interrupted write")
    assert read_record_reports(path, []).metric_history == {}


class SavedRun(Run):
    def seed_backend(self, seed: int) -> None:
        pass

    def execute(self, *args, **kwargs):
        raise AssertionError("Record report checks never execute training")

    def channels(self):
        return records().channels


class CheckingPlotter(Plotter):
    projected = []
    loaded = []

    def write_run(self, output):
        assert isinstance(self.record_index, ReportIndex)
        assert self.metric_groups("train")["val"]["loss.loss_0"][5] == 4.0

    def write_summary(self, summary, output):
        pass

    def comparison_runs(self, runs):
        return tuple(runs)

    def comparison_records(self, index):
        self.projected.append(index)
        return index

    def write_comparison(self, runs, load_records, output):
        for name in runs:
            self.loaded.append(load_records(name))


def saved_experiment(directory, *, variants=None, **kwargs):
    experiment = Experiment(
        directory,
        {"models": RunGroup(SavedRun, variants or {"a": {}, "b": {}})},
        **kwargs,
    )
    index = records()
    scores = RecordProcessor(index).scores("final")
    with experiment.runstore.session(experiment.runs.values()):
        for spec in experiment.runs.values():
            with experiment.runstore.attempt(spec) as attempt:
                experiment.runstore.save(attempt, index, scores)
                write_progress(attempt, index, None, None)
                assert (attempt / "metric-history.json").is_file()
                assert (attempt / "final-records.json").is_file()
    return experiment


@pytest.mark.filterwarnings("error:constrained_layout not applied")
def test_regression_figures_regenerate_from_saved_records(tmp_path):
    experiment = saved_experiment(
        tmp_path, variants={"one": {}}, plotter_cls=RegressionPlotter
    )
    (spec,) = experiment.runs.values()
    attempt = experiment.runstore.attempt_directory(spec)
    assert attempt is not None

    experiment.analyze(progress=False, resamples=10)

    plots = [
        attempt / "learning-curves.pdf",
        attempt / "actual-predicted.pdf",
        attempt / "residuals.pdf",
        attempt / "residual-distribution.pdf",
        tmp_path / "analysis" / "performance.pdf",
    ]
    for path in plots:
        assert path.read_bytes().startswith(b"%PDF-")


@pytest.mark.parametrize("count", [2, 10])
def test_standard_analysis_reads_reports_and_reuses_comparisons(
    tmp_path, monkeypatch, count
):
    from trainlib import run
    from trainlib import experiment as experiment_module
    from trainlib.utils import record_reports

    CheckingPlotter.projected, CheckingPlotter.loaded = [], []
    experiment = saved_experiment(
        tmp_path,
        variants={f"m{i:02d}": {} for i in range(count)},
        plotter_cls=CheckingPlotter,
    )
    read = record_reports.read_records
    paths = Counter()
    read_metadata = run.read_json

    def count_metadata(path):
        paths[path.name] += 1
        return read_metadata(path)

    def forbid_archive(path, channels):
        assert path.name == "final-records.json"
        return read(path, channels)

    monkeypatch.setattr(record_reports, "read_records", forbid_archive)
    monkeypatch.setattr(experiment_module, "read_records", forbid_archive)
    monkeypatch.setattr(run, "read_json", count_metadata)
    result = experiment.analyze(progress=False, resamples=10)
    assert result["rows"]
    assert paths == {
        "experiment.json": 1,
        "status.json": count,
        "config.json": count,
        "result.json": count,
    }
    assert count <= len(CheckingPlotter.projected) < 2 * count
    assert len(CheckingPlotter.loaded) == 2 * count
    assert all(
        one.values(NoteChannel) == other.values(NoteChannel)
        for one, other in zip(
            CheckingPlotter.loaded[:count],
            CheckingPlotter.loaded[count:],
            strict=True,
        )
    )


def test_full_archive_remains_available_to_custom_processors(tmp_path):
    class RawTabulator(Tabulator):
        requires_full_records = True

        def write_run(self, output):
            assert not isinstance(self.record_index, ReportIndex)
            assert len(self.record_index.select(session="train")) == 2

    experiment = saved_experiment(tmp_path, tabulator_cls=RawTabulator)
    experiment.analyze(plots=False, progress=False, resamples=10)
    for spec in experiment.runs.values():
        full = experiment.runstore.records(spec, experiment.channels)
        assert len(full.select(session="train")) == 2


def test_custom_figures_receive_complete_observations(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    class NoPlots(Plotter):
        def write_run(self, output):
            pass

        def write_summary(self, summary, output):
            pass

    captured = []

    def figure(index):
        captured.append(index.select(session="train"))
        return Figure()

    experiment = saved_experiment(
        tmp_path, plotter_cls=NoPlots, figures={"custom": figure}
    )
    monkeypatch.setattr("trainlib.experiment.save_figure", lambda *args: None)
    experiment.analyze(progress=False, resamples=10)
    assert len(captured) == 2
    assert all(len(index) == 2 for index in captured)


def test_resume_epoch_fallback_uses_only_metric_history(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from trainlib.utils import record_reports

    experiment = saved_experiment(tmp_path)
    restored = []
    output = SimpleNamespace(
        completed_scores=lambda *args: None,
        restore_run=lambda *args, **kwargs: restored.append(args),
    )
    monkeypatch.setattr(
        record_reports,
        "read_records",
        lambda *args: pytest.fail("Resume decoded record observations"),
    )
    group = experiment.groups["models"]
    run = experiment.group_runs["models"][0]
    assert group.restore(run, experiment.runstore, output)
    assert restored[0][1] == 5


def test_worker_reporting_keeps_epoch_progress_without_loading_archive(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from trainlib.utils import record_reports
    from trainlib.execution.process import ProcessRuns

    path, original = write_archive(tmp_path)
    write_record_reports(path, original)
    read = record_reports.read_records

    def forbid_archive(path, channels):
        assert path.name == "final-records.json"
        return read(path, channels)

    monkeypatch.setattr(record_reports, "read_records", forbid_archive)
    captured = []
    executor = ProcessRuns.__new__(ProcessRuns)
    executor.output = SimpleNamespace(
        start_phase=lambda *args, **kwargs: None,
        run_seconds=lambda name: 12.0,
        run_window=lambda name: None,
    )
    executor.load_records = read_record_reports
    executor.write_run = lambda records, directory: captured.append(records)
    job = SimpleNamespace(run=SavedRun({"name": "one"}), directory=tmp_path)
    executor._write_result(job)
    assert isinstance(captured[0], ReportIndex)
    assert read_json(tmp_path / "progress.json")["epochs"] == 5
