"""Canonical Trainer-based experiment execution.

This module effectively provides a clear in-package example for how one can
specialize ``Run`` config classes and the execution strategy in corresponding
``Experiment``. These definitions embody the fairly standard, expected training
flow for estimators, as implemented (and documented) by the ``Trainer``.
"""

from copy import deepcopy
from typing import Any
from pathlib import Path
from collections.abc import Iterable

from trainlib.record import RecordProcessor
from trainlib.channel import Channel
from trainlib.trainer import Trainer
from trainlib.channels import channel_map, LossChannel, DurationChannel
from trainlib.objective import ObjectiveData
from trainlib.experiment import Experiment
from trainlib.runs.train import TrainRun
from trainlib.utils.console import ConsoleDisplay
from trainlib.utils.artifacts import write_json
from trainlib.constructions.train import prepare_train_run, construct_train_run


class TrainExperiment[D: ObjectiveData, O](Experiment[TrainRun]):
    """Construct Trainers, train/select models, and save final records.

    Development note: this was once the base ``Experiment`` object prior to
    generalizing behavior around specific ``Run`` types. The ``Experiment``
    class is now aimed at supporting pretty ad hoc workflows for plugin-style
    packages that may not strictly want to run the standard ``Trainer.train()``
    loop in order to perform model updates or evaluation. The ``TrainRun`` type
    preserves this standard workflow spec, though, and that's used here to
    specialize an experiment type around the "standard" ``trainlib`` model
    optimization flow.
    """

    def prepare(self, spec: TrainRun) -> TrainRun:
        return prepare_train_run(
            {**super().prepare(spec), "session_name": "train"}
        )

    def run_channels(
        self, spec: TrainRun
    ) -> Iterable[type[Channel[Any, Any]]]:
        channels = [LossChannel, DurationChannel]
        if spec["measure_channel"] is not None:
            channels.append(channel_map[spec["measure_channel"]])
        return channels

    def construct(
        self, spec: TrainRun, directory: Path
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Construct the components and loaders for this training attempt.

        Returns ``Trainer`` constructor and ``Trainer.train()`` arguments.
        """
        return construct_train_run(spec)

    def _execute(
        self,
        spec: TrainRun,
        directory: Path,
        *,
        progress: bool,
        console: bool,
        output: ConsoleDisplay,
    ) -> None:
        """Build components and execute the provided run spec."""
        execution = deepcopy(spec)
        execution["chkpt_dir"] = str(directory / "checkpoints")
        execution["tblog_dir"] = str(directory / "tensorboard")

        # update reporting config to play nice with outer experiment logging
        reporting = execution["reporter"].setdefault("kwargs", {})
        reporting.update(
            run_label=spec["name"],
            progress=progress and reporting.get("progress", True),
            console=console and reporting.get("console", True),
            metadata={**(reporting.get("metadata") or {}), "run": spec},
        )

        # record the runtime configuration (can be re-run later independently)
        write_json(directory / "runtime.json", execution)

        trainer_args, train_args = self.construct(execution, directory)
        trainer_args["reporter"].output = output
        trainer = Trainer(**trainer_args)

        # run training session
        trainer.train(**train_args)

        # save trainer state checkpoint after completion
        trainer.save_state(directory / "state.pt")

        # get records observed after model selection
        final = trainer.record_index.select(session="final")

        # summarize final evaluations recorded by Trainer; this is suitable for
        # .scores() because it's a single epoch snapshot
        scores = {}
        if len(final):
            scores = RecordProcessor(final).scores("final")

        # save records and scores to disk for the run attempt
        self.runstore.save(directory, trainer.record_index, scores)

        # write result
        self.write_run(trainer.record_index, directory)
