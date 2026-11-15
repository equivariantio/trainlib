"""Configuration and execution for standard Trainer runs."""

from copy import deepcopy
from typing import Any
from pathlib import Path
from collections.abc import Mapping

from domainlib.environment import Environment
from domainlib.environments import construct_environment

from trainlib.run import Run, Scores, Component, RunConfig, DataConfig
from trainlib.losses import loss_map
from trainlib.record import RecordIndex, RecordProcessor
from trainlib.channel import Channel
from trainlib.trainer import Trainer
from trainlib.channels import channel_map, LossChannel, DurationChannel
from trainlib.measures import measure_map
from trainlib.reporters import reporter_map
from trainlib.dataloader import DataLoader
from trainlib.estimators import estimator_map
from trainlib.optimizers import optimizer_map
from trainlib.construction import (
    get_cls_from_map,
    _prepare_component,
    construct_component,
)
from trainlib.utils.config import merge_config
from trainlib.utils.session import preserve_rng_state
from trainlib.console.output import RunOutput
from trainlib.components.loss import loss_comp_map
from trainlib.utils.artifacts import write_json
from trainlib.constructions.data import prepare_data, construct_data
from trainlib.components.optimizer import optimizer_comp_map


class TrainRunConfig(RunConfig, total=False):
    """Run config for constructing a standard in-package Trainer setup."""

    estimator: Component
    optimizer: Component
    loss: Component
    val_loss: Component | None
    measure: Component | None
    measure_channel: str | None
    reporter: Component
    data: DataConfig
    auxiliary_splits: list[str]
    final_splits: list[str]
    device: str
    chkpt_dir: str
    tblog_dir: str
    trace_graph: bool
    max_epochs: int
    stop_after_epochs: int
    summarize_every: int
    chkpt_every: int
    session_name: str
    restore_best: bool


class TrainRun(Run[TrainRunConfig]):
    """Preparation and component assembly for standard training runs."""

    config_type = TrainRunConfig

    def prepare(self, run: TrainRunConfig) -> TrainRunConfig:
        """Fill and check a complete run config object.

        The provided ``TrainRunConfig`` mapping should include all desired components
        for the run instance in question. This method then extends that object
        with default settings and performs consistency checks on key attributes.
        """
        run = super().prepare(run)
        if not isinstance(run, dict):
            raise ValueError("TrainRun must resolve to a mapping")

        unknown = run.keys() - self.config_type.__annotations__.keys()
        if unknown:
            raise ValueError(f"Unknown run fields: {sorted(unknown)}")

        values: TrainRunConfig = {
            "name": "run",
            "seed": 0,
            "val_loss": None,
            "measure": None,
            "measure_channel": None,
            "reporter": {"name": "reporter", "kwargs": {}},
            "auxiliary_splits": [],
            "device": "cpu",
            "chkpt_dir": "chkpt/",
            "tblog_dir": "tblog/",
            "trace_graph": False,
            "max_epochs": 10,
            "stop_after_epochs": 5,
            "summarize_every": 1,
            "chkpt_every": 1,
            "session_name": "train",
            "restore_best": True,
            **run,
        }

        if not isinstance(values["device"], str) or not values["device"]:
            raise ValueError("Device must be a non-empty string")

        measure_channel = values["measure_channel"]
        if (values["measure"] is None) != (measure_channel is None):
            raise ValueError("Provide measure and measure_channel together")
        if measure_channel is not None:
            if not isinstance(measure_channel, str):
                raise ValueError(
                    "measure_channel must name a registered Channel class"
                )
            get_cls_from_map(channel_map, measure_channel, "measure channel")

        registries = {
            "estimator": estimator_map,
            "optimizer": optimizer_map,
            "loss": loss_map,
            "val_loss": loss_map,
            "measure": measure_map,
            "reporter": reporter_map,
        }
        for field, registry in registries.items():
            description = values.get(field)
            if description is None and field in {"val_loss", "measure"}:
                continue

            _prepare_component(description, registry, field)

        available = self.prepare_data(values)
        values.setdefault("final_splits", available)
        for field in ("auxiliary_splits", "final_splits"):
            names = values[field]
            message = (
                f"{field} must name distinct available datasets; "
                "auxiliary_splits excludes train and val"
            )
            if not isinstance(names, list):
                raise ValueError(message)
            for name in names:
                if not isinstance(name, str) or name not in available:
                    raise ValueError(message)
                if field == "auxiliary_splits" and name in {"train", "val"}:
                    raise ValueError(message)

            if len(names) != len(set(names)):
                raise ValueError(message)

        return values

    def prepare_data(self, run: TrainRunConfig) -> list[str]:
        """Validate the data description and produce data splits."""
        observations = run.get("observations", {})
        unknown = observations.keys() - {
            "dataset",
            "datasets",
            "split",
            "num_samples",
        }
        if unknown:
            raise ValueError(
                f"Unknown TrainRun observation settings: {sorted(unknown)}"
            )

        run["data"] = merge_config(
            run.get("data", {}),
            {
                key: value
                for key, value in observations.items()
                if key != "num_samples"
            },
        )
        available = prepare_data(run["data"])
        selected = (
            run["data"]["datasets"].values()
            if "datasets" in run["data"]
            else [run["data"]["dataset"]]
        )
        if any(isinstance(item, str) for item in selected) and not run.get(
            "environment"
        ):
            raise ValueError(
                "Named datasets require an environment description"
            )

        if "num_samples" in observations:
            count = observations["num_samples"]
            if (
                type(count) is not int
                or count <= 0
                or "datasets" in run["data"]
            ):
                raise ValueError(
                    "num_samples requires a positive count and one dataset"
                )

        return available

    def construct(
        self,
        run: TrainRunConfig | None = None,
        *,
        environment: Environment | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Construct Trainer/train args, including named evaluation loaders.

        The expected input is a complete run output from a call to ``prepare``,
        which produces a self-consistent, ready-to-go TrainRun config (which is
        serializable). This method constructs the actual component objects
        using that prepared spec, and readies them in the form expected by
        ``Trainer`` construction (the ``trainer_args``) and by the loop
        ``Trainer.train(...)`` (the ``train_args``).

        Note on seeding: the ``RunGroup`` manages trial seeding, and any
        standalone callers are expected to seed before this method is called
        (and here the RNG state is restored in the randomness-consuming
        environment construction step).
        """
        run = self.config if run is None else run

        with preserve_rng_state():
            if environment is None:
                environment = construct_environment(run.get("environment"))
            train_loader, evaluation = self.construct_data(run, environment)

        # build core train flow objects (model and optimizer/loss strategies)
        estimator = construct_component(
            run["estimator"], estimator_map, "estimator"
        )
        optimizer = construct_component(
            run["optimizer"], optimizer_map, "optimizer", optimizer_comp_map
        )
        loss = construct_component(
            run["loss"], loss_map, "loss", loss_comp_map
        )
        val_loss = (
            construct_component(
                run["val_loss"], loss_map, "validation loss", loss_comp_map
            )
            if run["val_loss"] is not None
            else None
        )

        # construct additional model measurement and reporting equipment
        measure = (
            construct_component(run["measure"], measure_map, "measure")
            if run["measure"] is not None
            else None
        )
        measure_channel = (
            get_cls_from_map(
                channel_map, run["measure_channel"], "measure channel"
            )
            if run["measure_channel"] is not None
            else None
        )
        reporter = construct_component(
            run["reporter"],
            reporter_map,
            "reporter",
            tblog_dir=run["tblog_dir"],
            trace_graph=run["trace_graph"],
        )

        trainer_args = {
            "estimator": estimator,
            "optimizer": optimizer,
            "loss": loss,
            "val_loss": val_loss,
            "measure": measure,
            "measure_channel": measure_channel,
            "reporter": reporter,
            "device": run["device"],
            "chkpt_dir": run["chkpt_dir"],
            "tblog_dir": run["tblog_dir"],
            "trace_graph": run["trace_graph"],
        }
        train_args = {
            "train_loader": train_loader,
            "val_loader": evaluation.get("val"),
            "aux_loaders": {
                name: evaluation[name] for name in run["auxiliary_splits"]
            },
            "final_loaders": {
                name: evaluation[name] for name in run["final_splits"]
            },
            **{
                key: run[key]
                for key in (
                    "max_epochs",
                    "stop_after_epochs",
                    "summarize_every",
                    "chkpt_every",
                    "session_name",
                    "restore_best",
                )
            },
        }

        return trainer_args, train_args

    def channels(self) -> list[type[Channel[Any, Any]]]:
        channels = [LossChannel, DurationChannel]
        if self.config["measure_channel"] is not None:
            channels.append(channel_map[self.config["measure_channel"]])
        return channels

    def construct_data(
        self, run: TrainRunConfig, environment: Environment | None
    ) -> tuple[DataLoader, dict[str, DataLoader]]:
        """Construct data loaders."""
        return construct_data(
            run["data"],
            environment=environment,
            num_samples=run.get("observations", {}).get("num_samples"),
            seed=run["seed"],
        )

    def execute(
        self,
        directory: Path,
        *,
        environment: Environment | None,
        observations: Mapping[str, Any],
        progress: bool,
        console: bool,
        output: RunOutput,
    ) -> tuple[RecordIndex, Scores]:
        """Build components and execute the provided run spec."""
        spec = self.config
        execution = deepcopy(spec)
        execution["observations"] = deepcopy(dict(observations))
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

        trainer_args, train_args = self.construct(
            execution, environment=environment
        )
        trainer_args["reporter"].output = output
        trainer = Trainer(**trainer_args)

        # run training session
        trainer.train(**train_args)

        # save trainer state checkpoint after completion
        trainer.save_state(directory / "state.pt")
        self.finalize(trainer, train_args, output=output, progress=progress)

        # get records observed after model selection
        final = trainer.record_index.select(session="final")

        # summarize final evaluations recorded by Trainer; this is suitable for
        # .scores() because it's a single epoch snapshot
        scores = {}
        if len(final):
            scores = RecordProcessor(final).scores("final")

        return trainer.record_index, scores

    def finalize(
        self,
        trainer: Trainer,
        train_args: Mapping[str, Any],
        *,
        output: RunOutput,
        progress: bool,
    ) -> None:
        """Optional method for recording additional model evaluations."""
