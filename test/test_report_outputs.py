from trainlib.run import Run
from trainlib.record import RecordIndex
from trainlib.plotter import Plotter
from trainlib.run_group import RunGroup
from trainlib.tabulator import Tabulator
from trainlib.experiment import Experiment


class ReportRun(Run):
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
        return RecordIndex(), {"test": {"mse": 1.0}}


def test_custom_processors_receive_run_and_summary_calls(tmp_path):
    calls = []

    class Tables(Tabulator):
        def write_run(self, output):
            calls.append("tables-run")

        def write_summary(self, summary, output):
            assert summary
            calls.append("tables-summary")

        def write_publication(self, summary, output, **kwargs):
            calls.append("publication")

    class Figures(Plotter):
        def write_run(self, output):
            calls.append("plots-run")

        def write_summary(self, summary, output):
            assert not len(self.record_index)
            calls.append("plots-summary")

    experiment = Experiment(
        tmp_path / "experiment",
        {"reports": RunGroup(ReportRun, {"one": {}})},
        plotter_cls=Figures,
        tabulator_cls=Tables,
    )
    experiment.run(analyze=False, progress=False, console=False)
    assert calls == ["tables-run", "plots-run"]
    calls.clear()
    experiment.analyze(publication={}, resamples=10)
    assert calls == [
        "tables-summary",
        "publication",
        "tables-run",
        "plots-run",
        "plots-summary",
        "plots-summary",
    ]
    calls.clear()
    experiment.analyze(plots=False, resamples=10)
    assert calls == ["tables-summary", "tables-run"]


def test_comparison_hook_receives_group_and_experiment_selections(tmp_path):
    selections = []

    class Figures(Plotter):
        def write_run(self, output):
            pass

        def write_summary(self, summary, output):
            pass

        def write_comparison(self, runs, load_records, output):
            for name in runs:
                assert isinstance(load_records(name), RecordIndex)
            selections.append((set(runs), output))

    experiment = Experiment(
        tmp_path,
        {
            "first": RunGroup(ReportRun, {"one": {}}),
            "second": RunGroup(ReportRun, {"two": {}}),
        },
        plotter_cls=Figures,
    )
    experiment.run(analyze=False, progress=False, console=False)
    experiment.analyze(resamples=10, regenerate_runs=False)
    assert [names for names, _ in selections] == [
        {"first/one-0", "second/two-0"},
        {"first/one-0"},
        {"second/two-0"},
    ]
    assert selections[1][1] == tmp_path / "analysis/run-groups/first"
