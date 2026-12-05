"""Run wiring for in-package training loops with PyTorch."""

from typing import Any, cast
from pathlib import Path
from functools import cached_property
from contextlib import AbstractContextManager
from collections import ChainMap
from collections.abc import Mapping, Callable

from domainlib.dataset import BatchedDataset

from trainlib.run import Component
from trainlib.measure import Measure
from trainlib.trainer import Trainer
from trainlib.backends import require_backend
from trainlib.datasets import dataset_map
from trainlib.measures import measure_map
from trainlib.reporter import Reporter
from trainlib.reporters import reporter_map
from trainlib.runs.train import TrainRun, TrainRunConfig
from trainlib.construction import construct_component


class TorchTrainRunConfig(TrainRunConfig, total=False):
    tblog_dir: str
    trace_graph: bool


class TorchTrainRun(TrainRun):
    """Construct and execute a training run with Torch components."""

    config_type = TorchTrainRunConfig
    final_state_name = "state.pt"
    evaluation_exclude = ("sampler", "batch_sampler")

    @cached_property
    def registries(self) -> Mapping[str, Mapping[str, Callable[..., Any]]]:
        require_backend("torch", "torch")

        from trainlib.backends.torch.losses import loss_map
        from trainlib.backends.torch.dataset import TorchRandomXYDataset
        from trainlib.backends.torch.measure import TorchRegressionMeasure
        from trainlib.backends.torch.reporter import TorchReporter
        from trainlib.backends.torch.estimators import estimator_map
        from trainlib.backends.torch.optimizers import optimizer_map
        from trainlib.backends.torch.dataloaders import dataloader_map

        return {
            "estimator": estimator_map,
            "optimizer": optimizer_map,
            "loss": loss_map,
            "dataset": ChainMap[str, type[BatchedDataset]](
                {"random_xy_dataset": TorchRandomXYDataset}, dataset_map
            ),
            "dataloader": dataloader_map,
            "measure": ChainMap[str, type[Measure]](
                {"regression_measure": TorchRegressionMeasure}, measure_map
            ),
            "reporter": ChainMap[str, type[Reporter]](
                {"reporter": TorchReporter, "torch_reporter": TorchReporter},
                reporter_map,
            ),
        }

    def prepare(self, config: TrainRunConfig) -> TorchTrainRunConfig:
        values = cast(TorchTrainRunConfig, super().prepare(config))
        kwargs = values["reporter"]["kwargs"]
        if "trace_graph" in values:
            kwargs.setdefault("trace_graph", values.pop("trace_graph"))
        if "tblog_dir" in values:
            kwargs.setdefault("tblog_dir", values.pop("tblog_dir"))
        return values

    def _configure_reporter(
        self, component: Component, directory: Path
    ) -> None:
        from trainlib.backends.torch.reporter import TorchReporter

        cls = self.registries["reporter"][component["name"]]
        if isinstance(cls, type) and issubclass(cls, TorchReporter):
            component["kwargs"]["tblog_dir"] = str(directory / "tensorboard")

    def _construct_objective(
        self, field: str, component: Component, run: TrainRunConfig
    ) -> Any:
        from trainlib.components.loss import loss_comp_map
        from trainlib.components.optimizer import optimizer_comp_map

        references = {"loss": loss_comp_map, "optimizer": optimizer_comp_map}
        return construct_component(
            component, self.registries[field], field, references.get(field)
        )

    def build_trainer(self, **kwargs: Any) -> Trainer:
        from trainlib.backends.torch.trainer import TorchTrainer

        return TorchTrainer(**kwargs)

    def seed_backend(self, seed: int) -> None:
        from trainlib.backends.torch.session import seed_torch

        seed_torch(seed)

    @classmethod
    def configure_worker(cls, threads: int) -> None:
        from trainlib.backends.torch.session import configure_worker_threads

        configure_worker_threads(threads)

    def preserve_backend_rng(self) -> AbstractContextManager[None]:
        from trainlib.backends.torch.session import preserve_torch_rng_state

        return preserve_torch_rng_state()
