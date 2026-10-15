"""
Lightweight orchestration of independent Trainer runs
"""

import json
from copy import deepcopy
from typing import Any, Unpack
from pathlib import Path
from dataclasses import asdict, replace
from collections.abc import Mapping, Callable, Iterable, Sequence

from tqdm import tqdm

from trainlib.run import Run, Scores, RunSpec, RunStore
from trainlib.record import RecordIndex, RecordChannel
from trainlib.trainer import Trainer
from trainlib.analysis import AnalysisKwargs, ExperimentAnalysis
from trainlib.channels import TRAINING_CHANNELS
from trainlib.reporter import Reporter, ReporterKwargs
from trainlib.objective import ObjectiveData
from trainlib.tabulator import Tabulator
from trainlib.utils.session import seed_all_backends
from trainlib.utils.artifacts import write_json


class Experiment[D: ObjectiveData, O]:
    """
    Execution manager for model training experiments.

    Experiments are generic in the structure of objective data (``D``) and a
    measurement type (``O``), and executed training runs share these type
    variables, having type ``Run[D, O]``. Each such run corresponds to a
    particular estimator config, objective components, data loaders and
    training parameters. Experiment constructs a Trainer and Reporter for each
    attempt using those components and its managed execution settings.

    A supplied ``build`` function constructs each of the ``Run`` instances for
    the grid of model configs and seeds that should be recorded in the
    experiment's scope. In effect, an ``Experiment`` fixes the objective and
    shape of measurements to record, then iterates over the provided
    model/seed/etc settings, indexing those measurements for each model/eval
    setup. Builders may be functions or callable objects, such as
    ``ConfigRunBuilder`` for registered objects constructed from config.

    Experiment-level training overrides are persisted in RunSpec and must be
    JSON-compatible. Live components, loaders and writers are supplied by the
    builder's Run instead.

    Other involved constructs:

    - ``RunStore`` objects facilitate consistent access and storage (reads and
      writes to disk) of experiment metadata, run checkpoints, etc.
    - ``ExperimentAnalysis`` prepares record-based outputs.

    The ``evaluate`` method can be overridden to modify the final evaluation
    protocol.

    Experiment directory structure:

    .. code-block:: text

        <experiment>/
            analysis/
            runs/
            ├── <run-key>/
            │   ├── status.json
            │   ├── attempt-<uuid4>/
            │   │   ├── checkpoints/
            │   │   ├── tensorboard/
            │   │   ├── config.json
            │   │   ├── result.json
            │   │   ├── records.json
            │   │   ├── training.json
            │   │   │
            │   │   ├── state.pt
            │   │   │
            │   │   └── history.csv
            │   │   ...
            │   └── attempt-<uuid4>/
            │   ...
            └── <run-key>/

    """

    def __init__(
        self,
        output: str | Path,
        model_configs: Mapping[str, Mapping[str, Any]],
        seeds: Sequence[int],
        build: Callable[[RunSpec], Run[D, O]],
        *,
        train_kwargs: Mapping[str, Any] | None = None,
        analysis: ExperimentAnalysis[O] | None = None,
        metadata: Mapping[str, Any] | None = None,
        device: str | None = None,
        reporter_type: type[Reporter[D, O]] = Reporter,
        reporter_kwargs: ReporterKwargs | None = None,
        channels: Iterable[RecordChannel[Any, Any]] = (),
    ) -> None:
        # dump and (re-)parse model configs
        self.model_configs = json.loads(
            json.dumps(dict(model_configs), allow_nan=False)
        )

        self.seeds = tuple(seeds)
        seeds_valid = self.seeds and len(set(self.seeds)) == len(self.seeds)
        if not self.model_configs or not seeds_valid:
            raise ValueError("Provide model configs and unique seeds")

        for name, config in self.model_configs.items():
            if not isinstance(config, dict):
                raise ValueError(
                    f"Model configuration must be a mapping: {name}"
                )

            # perform a static validity check on each run setup
            # (does nothing if okay, throws ValueError if improper)
            for seed in self.seeds:
                RunStore.run_key(RunSpec(method=name, seed=seed))

        self.build = build
        self.train_kwargs = dict(train_kwargs or {})
        try:
            json.dumps(self.train_kwargs, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Experiment training overrides must be JSON-compatible; "
                "supply live loaders and writers through the builder's Run"
            ) from error

        self.analysis: ExperimentAnalysis[O] = analysis or ExperimentAnalysis()
        self.device = device
        self.reporter_type = reporter_type
        self.reporter_kwargs: ReporterKwargs = dict(reporter_kwargs or {})

        self.runstore = RunStore(output, metadata=metadata)
        definitions = RecordIndex(channels=TRAINING_CHANNELS)
        definitions.register(*channels)

        if self.analysis.channel is not None:
            definitions.register(self.analysis.channel)

        self.channels = definitions.channels

    @property
    def specs(self) -> list[RunSpec]:
        """
        Method/seed run configurations.
        """

        return [
            RunSpec(
                method=method,
                seed=seed,
                config=deepcopy(config),
                train_kwargs=dict(self.train_kwargs),
            )
            for method, config in self.model_configs.items()
            for seed in self.seeds
        ]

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
        Iterate over the run config grid and perform training/evaluation.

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

        specs = self.specs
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
                bar.set_postfix(method=spec.method, seed=spec.seed)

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
                        err_str = f"{spec.method} [{spec.seed}]: {error}"
                        tqdm.write(err_str)

                    if not continue_on_error:
                        raise
                else:
                    completed.append(run_key)

                bar.update(1)

        result = {"completed": completed, "failures": failures}
        if analyze and completed:
            result["summary"] = self.analyze(
                allow_partial=bool(failures),
                regenerate_runs=False,
            )

        return result

    def _execute(
        self,
        spec: RunSpec,
        directory: Path,
        *,
        progress: bool,
        console: bool,
    ) -> None:
        """
        Build components, assemble the managed context and execute the run.

        Experiment training options override the builder's Run attributes.
        Reporting settings come from Experiment; attempt paths, labels and
        resolved metadata are supplied during construction. No user-created
        Trainer or Reporter is reconfigured.
        """

        # seed before building components to control any initialization
        seed_all_backends(spec.seed)

        run = replace(self.build(deepcopy(spec)), **(spec.train_kwargs or {}))

        # JSON records contain session settings, not live loaders or writers.
        options = {
            "max_epochs": run.max_epochs,
            "stop_after_epochs": run.stop_after_epochs,
            "summarize_every": run.summarize_every,
            "chkpt_every": run.chkpt_every,
            "session_name": "train",
            "restore_best": run.restore_best,
        }

        reporting: ReporterKwargs = {
            "trace_graph": run.trace_graph,
            **self.reporter_kwargs,
            "tblog_dir": directory / "tensorboard",
            "run_label": f"{spec.method} / seed {spec.seed}",
            "progress_position": 1,
            "progress": (
                progress and self.reporter_kwargs.get("progress", True)
            ),
            "console": console and self.reporter_kwargs.get("console", True),
            "metadata": {
                **(self.reporter_kwargs.get("metadata") or {}),
                **asdict(spec),
                "train_kwargs": options,
            },
        }

        reporter = self.reporter_type(**reporting)
        trainer = Trainer(
            estimator=run.estimator,
            optimizer=run.optimizer,
            loss=run.loss,
            val_loss=run.val_loss,
            measure=run.measure,
            reporter=reporter,
            device=run.device if run.device is not None else self.device,
            chkpt_dir=directory / "checkpoints",
            tblog_dir=directory / "tensorboard",
            trace_graph=reporting.get("trace_graph", False),
        )

        # store training config snapshot
        write_json(
            directory / "training.json",
            {
                "options": options,
                "device": trainer.device,
                "estimator": type(trainer.estimator).__name__,
                "loss": type(trainer.loss).__name__,
                "optimizer": type(trainer.optimizer).__name__,
                "summary_writer": (
                    type(run.summary_writer).__name__
                    if run.summary_writer is not None
                    else None
                ),
            },
        )

        # run core train loop
        trainer.train(
            run.train_loader,
            run.val_loader,
            run.aux_loaders,
            summary_writer=run.summary_writer,
            **options,
        )

        # checkpoint trainer state
        trainer.save_state(directory / "state.pt")

        scores = self.evaluate(trainer, run)

        # save records and scores for the run attempt
        self.runstore.save(directory, trainer.record_index, scores)

        self.analysis.write_run(trainer.record_index, directory)

        if console and len(trainer.record_index.select(session="final")):
            text = Tabulator(trainer.record_index).text("final")
            if text:
                tqdm.write(f"{reporter.run_label} — returned model\n{text}")

    def evaluate(self, trainer: Trainer[Any, D, O], run: Run[D, O]) -> Scores:
        """
        Record final losses and measurements for the returned model.
        """

        loaders = run.evaluation_loaders
        if loaders is None:
            loaders = {"train": run.train_loader}
            if run.val_loader is not None:
                loaders["val"] = run.val_loader
            loaders.update(
                (f"aux{index}", loader)
                for index, loader in enumerate(run.aux_loaders or [])
            )

        session, epoch = trainer._session_name, trainer._epoch
        trainer._session_name, trainer._epoch = "final", 0
        try:
            for name, loader in loaders.items():
                trainer._eval_epoch(loader, name)
        finally:
            trainer._session_name, trainer._epoch = session, epoch

        records = trainer.record_index.select(session="final")
        return self.analysis.scores(records)

    def records(self, method: str, seed: int) -> RecordIndex:
        return self.runstore.records(
            self.runstore.spec(method, seed),
            channels=self.channels,
        )

    def analyze(
        self,
        *,
        methods: Sequence[str] | None = None,
        **kwargs: Unpack[AnalysisKwargs],
    ) -> dict[str, Any]:
        """
        Regenerate selected outputs from saved results, without inference.
        """

        self.runstore.verify(self.specs)

        return self.analysis.analyze(
            self.runstore,
            methods=list(self.model_configs) if methods is None else methods,
            seeds=self.seeds,
            channels=self.channels,
            **kwargs,
        )
