"""
Lightweight orchestration of independent Trainer runs
"""

from copy import deepcopy
from typing import Any, Unpack
from pathlib import Path
from collections.abc import Mapping, Callable, Iterable, Sequence

from tqdm import tqdm

from trainlib.run import Run, RunStore
from trainlib.record import RecordIndex
from trainlib.channel import Channel
from trainlib.trainer import Trainer
from trainlib.analysis import AnalysisKwargs, ExperimentAnalysis
from trainlib.channels import channel_map, LossChannel, DurationChannel
from trainlib.objective import ObjectiveData
from trainlib.construction import prepare_run, construct_run
from trainlib.utils.artifacts import write_json


class Experiment[D: ObjectiveData, O]:
    """
    Execution manager for model training experiments.

    Experiments are generic in the structure of objective data (``D``) and a
    measurement type (``O``), and executed Trainers share these type variables.
    Each ``Run`` configuration corresponds to a particular estimator config,
    objective components, data loaders and training parameters. Experiment
    constructs a Trainer and Reporter for each attempt using those components
    and its managed execution settings.

    An optional ``build`` function completes each named ``Run`` after common
    fields are merged. It returns configuration descriptions before any live
    components are constructed. In effect, an ``Experiment`` fixes the
    objective and shape of measurements to record, then iterates over the
    provided model/seed/etc settings, indexing those measurements for each
    model/eval setup. Builders may be functions or callable objects returning
    Runs.

    Other involved constructs:

    - ``RunStore`` objects facilitate consistent access and storage (reads and
      writes to disk) of experiment metadata, run checkpoints, etc.
    - ``ExperimentAnalysis`` prepares record-based outputs.

    The ``evaluate`` method can be overridden to modify the final evaluation
    protocol.

    The Experiment directory structure is shaped as follows:

    .. code-block:: text

        <experiment>/
            analysis/
            runs/
            ├── <run-key-1>/
            │   ├── status.json
            │   ├── attempt-<uuid4>/
            │   │   ├── checkpoints/
            │   │   ├── tensorboard/
            │   │   ├── config.json
            │   │   ├── result.json
            │   │   ├── records.json
            │   │   ├── runtime.json
            │   │   │
            │   │   ├── state.pt
            │   │   │
            │   │   └── history.csv
            │   │   ...
            │   └── attempt-<uuid4>/
            │   ...
            └── <run-key-N>/

    """

    def __init__(
        self,
        output: str | Path,
        runs: Mapping[str, Run],
        *,
        common: Run | None = None,
        build: Callable[[Run], Run] | None = None,
        analysis: ExperimentAnalysis[O] | None = None,
        metadata: Mapping[str, Any] | None = None,
        channels: Iterable[type[Channel[Any, Any]]] = (),
    ) -> None:
        if not runs:
            raise ValueError("Provide named runs")

        self.runs: dict[str, Run] = {}
        for name, partial in runs.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Run names must be non-empty strings")

            fields: Run = deepcopy({**(common or {}), **partial, "name": name})
            completed = fields if build is None else build(fields)

            # names and training record session managed by the experiment
            self.runs[name] = prepare_run(
                {
                    **completed,
                    "name": name,
                    "session_name": "train",
                }
            )

        self.analysis: ExperimentAnalysis[O] = analysis or ExperimentAnalysis()
        self.runstore = RunStore(output, metadata=metadata)

        definitions = RecordIndex(channels=(LossChannel, DurationChannel))
        definitions.register(*channels)
        for run in self.runs.values():
            if run["measure_channel"] is not None:
                definitions.register(channel_map[run["measure_channel"]])

        if self.analysis.channel is not None:
            definitions.register(self.analysis.channel)

        self.channels = definitions.channels

    def run(
        self,
        *,
        resume: bool = False,
        continue_on_error: bool = False,
        analyze: bool = True,
        progress: bool = True,
        console: bool = True,
    ) -> dict[str, Any]:
        """
        Iterate over the named run configs and perform training/evaluation.

        A ``RunStore.session`` facilitates safe, consistent interaction with
        experiment directories (e.g., with write locks, erroring if the
        directory exists but ``resume=False``, etc).

        Note that runs can fail, but directories holding any partial status
        will be retained. By default, a failed run will kill the session, but
        ``continue_on_error=True`` will attempt to continue to the next run
        upon failure. Reports will also handle partial results, aggregating
        details only using successfully completed runs.

        Note: when resuming, all config combinations are iterated over as if
        starting from scratch, with completed runs being skipped. This means we
        don't pick up at some paused "cursor" location where a previous run
        left off and only continue forward, but ``resume=True`` will retry
        previously failed configurations.
        """

        specs = list(self.runs.values())
        completed, failures = [], {}

        with (
            self.runstore.session(specs, resume=resume),
            tqdm(
                total=len(specs),
                desc="Experiment",
                unit="run",
                disable=not progress,
            ) as bar,
        ):
            for spec in specs:
                run_key = self.runstore.run_key(spec)
                bar.set_postfix(run=spec["name"], seed=spec["seed"])

                # skip the run config if it's already been completed
                if self.runstore.result(spec) is not None:
                    completed.append(run_key)
                    bar.update(1)
                    continue

                try:
                    with self.runstore.attempt(spec) as directory:
                        self._execute(
                            spec,
                            directory,
                            progress=progress,
                            console=console,
                        )
                except Exception as error:
                    failures[run_key] = str(error)

                    if console:
                        err_str = f"{spec['name']}: {error}"
                        tqdm.write(err_str)

                    if not continue_on_error:
                        raise
                else:
                    completed.append(run_key)

                bar.update(1)

        result = {"completed": completed, "failures": failures}
        if analyze and completed and any(
            spec["final_splits"] for spec in self.runs.values()
        ):
            result["summary"] = self.analyze(
                allow_partial=bool(failures),
                regenerate_runs=False,
            )

        return result

    def _execute(
        self,
        spec: Run,
        directory: Path,
        *,
        progress: bool,
        console: bool,
    ) -> None:
        """
        Build components and execute the provided run spec.
        """

        execution = deepcopy(spec)
        execution["chkpt_dir"] = str(directory / "checkpoints")
        execution["tblog_dir"] = str(directory / "tensorboard")
        reporting = execution["reporter"].setdefault("kwargs", {})
        reporting.update(
            run_label=spec["name"],
            progress_position=1,
            progress=progress and reporting.get("progress", True),
            console=console and reporting.get("console", True),
            metadata={**(reporting.get("metadata") or {}), "run": spec},
        )
        # record the runtime configuration (can be re-run later independently)
        write_json(directory / "runtime.json", execution)

        trainer_args, train_args, _ = construct_run(execution)
        trainer = Trainer(**trainer_args)

        # start train session
        trainer.train(**train_args)
        # checkpoint trainer state
        trainer.save_state(directory / "state.pt")
        # summarize final evaluations recorded by Trainer
        final = trainer.record_index.select(session="final")
        scores = self.analysis.scores(final) if len(final) else {}
        # save records and scores for the run attempt
        self.runstore.save(directory, trainer.record_index, scores)
        # write result
        self.analysis.write_run(trainer.record_index, directory)

    def records(self, name: str) -> RecordIndex:
        """
        Passthrough record accessor for the provided run name.
        """

        return self.runstore.records(
            self.runstore.spec(name),
            channels=self.channels,
        )

    def analyze(
        self,
        *,
        methods: Sequence[str] | None = None,
        **kwargs: Unpack[AnalysisKwargs],
    ) -> dict[str, Any]:
        """
        Regenerate selected outputs statically from saved results.
        """

        self.runstore.verify(self.runs.values())

        return self.analysis.analyze(
            self.runstore,
            methods=methods,
            channels=self.channels,
            **kwargs,
        )
