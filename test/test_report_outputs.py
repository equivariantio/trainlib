from trainlib.run import Run
from trainlib.record import RecordIndex
from trainlib.plotter import Plotter
from trainlib.tabulator import Tabulator
from trainlib.experiment import Experiment


class ReportExperiment(Experiment[Run]):
    def _execute(self, spec, directory, *, progress, console, output):
        self.runstore.save(directory, RecordIndex(), {"test": {"mse": 1.0}})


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

    experiment = ReportExperiment(
        tmp_path / "experiment",
        {"one": {}},
        plotter=Figures,
        tabulator=Tables,
    )
    experiment.run(analyze=False, progress=False, console=False)
    experiment.analyze(publication={}, resamples=10)
    assert calls == [
        "tables-summary",
        "publication",
        "tables-run",
        "plots-run",
        "plots-summary",
    ]
    calls.clear()
    experiment.analyze(plots=False, resamples=10)
    assert calls == ["tables-summary", "tables-run"]
