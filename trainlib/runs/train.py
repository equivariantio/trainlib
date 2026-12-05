"""Configuration and execution for standard Trainer runs."""

from abc import abstractmethod
from copy import deepcopy
from typing import Any
from pathlib import Path
from collections.abc import Mapping, Callable

from domainlib.environment import Environment
from domainlib.environments import construct_environment

from trainlib.run import Run, Scores, Component, RunConfig, DataConfig
from trainlib.record import RecordIndex, RecordProcessor
from trainlib.channel import Channel
from trainlib.trainer import Trainer
from trainlib.channels import channel_map, LossChannel, DurationChannel
from trainlib.measures import measure_map
from trainlib.reporters import reporter_map
from trainlib.dataloader import DataLoader
from trainlib.construction import (
    get_cls_from_map,
    _prepare_component,
    construct_component,
)
from trainlib.utils.config import merge_config
from trainlib.console.output import RunOutput
from trainlib.utils.artifacts import write_json
from trainlib.constructions.data import prepare_data, construct_data


class TrainRunConfig(RunConfig, total=False):
    """Run config for constructing a standard in-package Trainer setup."""

    estimator: Component
    optimizer: Component
    loss: Component
    val_loss: Component | None
    measure: Component | None
    measure_channel: str | None
    measures: dict[str, Component]
    reporter: Component
    data: DataConfig
    auxiliary_splits: list[str]
    final_splits: list[str]
    device: str
    chkpt_dir: str
    max_epochs: int
    stop_after_epochs: int
    summarize_every: int
    chkpt_every: int
    session_name: str
    restore_best: bool


class TrainRun(Run[TrainRunConfig]):
    """Preparation and component assembly for standard training runs."""

    config_type = TrainRunConfig
    final_state_name: str | None = None
    evaluation_exclude: tuple[str, ...] = ()

    @property
    @abstractmethod
    def registries(self) -> Mapping[str, Mapping[str, Callable[..., Any]]]:
        """Constructor maps for the estimator, optimizer, loss and data."""
        ...

    @abstractmethod
    def build_trainer(self, **kwargs: Any) -> Trainer:
        """Create the backend's Trainer from the assembled components."""
        ...

    def _construct_objective(
        self, field: str, component: Component, run: TrainRunConfig
    ) -> Any:
        return construct_component(component, self.registries[field], field)

    def _measure_components(self, run: TrainRunConfig) -> dict[str, Component]:
        measures = run.get("measures", {})
        if not isinstance(measures, dict):
            raise ValueError("measures must map channel names to measures")

        measure, channel = run["measure"], run["measure_channel"]
        if (measure is None) != (channel is None):
            raise ValueError("Provide measure and measure_channel together")
        if measure is None:
            return measures
        if not isinstance(channel, str):
            raise ValueError(
                "measure_channel must name a registered Channel class"
            )
        if channel in measures:
            raise ValueError(f"Duplicate measure channel: {channel}")
        return {**measures, channel: measure}

    def prepare(self, config: TrainRunConfig) -> TrainRunConfig:
        """Fill and check a complete run config object.

        The provided ``TrainRunConfig`` mapping should include all desired
        components for the run instance in question. This method then extends
        that object with default settings and performs consistency checks on
        key attributes.
        """
        run = super().prepare(config)
        if not isinstance(run, dict):
            raise ValueError("TrainRun must resolve to a mapping")

        unknown = run.keys() - self.config_type.__annotations__.keys()
        if unknown:
            raise ValueError(f"Unknown run fields: {sorted(unknown)}")

        device = run.get("device", "cpu")
        if not isinstance(device, str) or not device:
            raise ValueError("Device must be a non-empty string")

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
            "max_epochs": 10,
            "stop_after_epochs": 5,
            "summarize_every": 1,
            "chkpt_every": 1,
            "session_name": "train",
            "restore_best": True,
            **run,
        }

        for field in ("estimator", "optimizer", "loss"):
            _prepare_component(
                values.get(field), self.registries[field], field
            )
        if values["val_loss"] is not None:
            _prepare_component(
                values["val_loss"], self.registries["loss"], "val_loss"
            )
        _prepare_component(
            values["reporter"],
            self.registries.get("reporter", reporter_map),
            "reporter",
        )
        measures = self.registries.get("measure", measure_map)
        for channel, measure in self._measure_components(values).items():
            get_cls_from_map(channel_map, channel, "measure channel")
            _prepare_component(measure, measures, "measure")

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
        available = prepare_data(
            run["data"],
            dataset_map=self.registries["dataset"],
            dataloader_map=self.registries["dataloader"],
        )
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

        with self.preserve_rng_state():
            description = run.get("environment")
            if environment is None and description is not None:
                environment = construct_environment(dict(description))
            train_loader, evaluation = self.construct_data(run, environment)

        # build core train flow objects (model and optimizer/loss strategies)
        estimator = self._construct_objective(
            "estimator", run["estimator"], run
        )
        optimizer = self._construct_objective(
            "optimizer", run["optimizer"], run
        )
        loss = self._construct_objective("loss", run["loss"], run)
        val_loss = (
            self._construct_objective("loss", run["val_loss"], run)
            if run["val_loss"] is not None
            else None
        )

        # construct additional model measurement and reporting equipment
        measure_registry = self.registries.get("measure", measure_map)
        measures = {
            channel_map[channel]: construct_component(
                component, measure_registry, "measure"
            )
            for channel, component in self._measure_components(run).items()
        }
        reporter = construct_component(
            run["reporter"],
            self.registries.get("reporter", reporter_map),
            "reporter",
        )

        trainer_args = {
            "estimator": estimator,
            "optimizer": optimizer,
            "loss": loss,
            "val_loss": val_loss,
            "measures": measures,
            "reporter": reporter,
            "device": run["device"],
            "chkpt_dir": run["chkpt_dir"],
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
        return [
            LossChannel,
            DurationChannel,
            *(
                channel_map[name]
                for name in self._measure_components(self.config)
            ),
        ]

    def construct_data(
        self, run: TrainRunConfig, environment: Environment | None
    ) -> tuple[DataLoader, dict[str, DataLoader]]:
        """Construct data loaders."""
        return construct_data(
            run["data"],
            dataset_map=self.registries["dataset"],
            dataloader_map=self.registries["dataloader"],
            evaluation_exclude=self.evaluation_exclude,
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

        # update reporting config to play nice with outer experiment logging
        reporting = execution["reporter"].setdefault("kwargs", {})
        reporting.update(
            run_label=spec["name"],
            progress=progress and reporting.get("progress", True),
            console=console and reporting.get("console", True),
            metadata={**(reporting.get("metadata") or {}), "run": spec},
        )
        self._configure_reporter(execution["reporter"], directory)

        # record the runtime configuration (can be re-run later independently)
        write_json(directory / "runtime.json", execution)

        trainer_args, train_args = self.construct(
            execution, environment=environment
        )
        trainer_args["reporter"].output = output
        trainer = self.build_trainer(**trainer_args)

        # run training session
        trainer.train(**train_args)

        # save trainer state checkpoint after completion
        state_name = (
            self.final_state_name or f"state{trainer.checkpoint_suffix}"
        )
        trainer.save_state(directory / state_name)
        self.finalize(trainer, train_args, output=output, progress=progress)

        # get records observed after model selection
        final = trainer.record_index.select(session="final")

        # summarize final evaluations recorded by Trainer; this is suitable for
        # .scores() because it's a single epoch snapshot
        scores = {}
        if len(final):
            scores = RecordProcessor(final).scores("final")

        return trainer.record_index, scores

    def _configure_reporter(
        self, component: Component, directory: Path
    ) -> None:
        """Optionally configure backend-specific artifacts for this attempt."""

    def finalize(
        self,
        trainer: Trainer,
        train_args: Mapping[str, Any],
        *,
        output: RunOutput,
        progress: bool,
    ) -> None:
        """Optional method for recording additional model evaluations."""
