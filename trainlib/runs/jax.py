"""Run wiring for in-package training loops with JAX and Flax NNX."""

from typing import Any, cast
from functools import partial, cached_property
from collections import ChainMap
from collections.abc import Mapping, Callable

import numpy as np
from domainlib.dataset import BatchedDataset

from trainlib.run import Component
from trainlib.measure import Measure
from trainlib.trainer import Trainer
from trainlib.backends import require_backend
from trainlib.datasets import dataset_map
from trainlib.measures import measure_map
from trainlib.runs.train import TrainRun, TrainRunConfig
from trainlib.construction import _prepare_component, construct_component
from trainlib.dataloaders.memory import (
    SupervisedDataLoader,
    UnsupervisedDataLoader,
)


class JaxTrainRunConfig(TrainRunConfig, total=False):
    jit_batch: bool


def _collate_rows(rows: list[Any]) -> tuple[np.ndarray, ...]:
    """Stack numeric input and label fields along the batch axis."""
    return tuple(np.stack(field) for field in zip(*rows, strict=True))


class JaxTrainRun(TrainRun):
    """Construct and execute a training run with NNX components."""

    config_type = JaxTrainRunConfig

    @cached_property
    def registries(self) -> Mapping[str, Mapping[str, Callable[..., Any]]]:
        require_backend("jax", "jax", "flax", "optax")

        from trainlib.backends.jax.losses import (
            SupervisedJaxLoss,
            UnsupervisedJaxLoss,
        )
        from trainlib.backends.jax.dataset import JaxRandomXYDataset
        from trainlib.backends.jax.measure import JaxRegressionMeasure
        from trainlib.backends.jax.estimators import estimator_map
        from trainlib.backends.jax.optimizers import SimpleJaxOptimizer

        return {
            "estimator": estimator_map,
            "optimizer": {"simple_optimizer": SimpleJaxOptimizer},
            "loss": {
                "supervised_loss": SupervisedJaxLoss,
                "unsupervised_loss": UnsupervisedJaxLoss,
            },
            "dataset": ChainMap[str, type[BatchedDataset]](
                {"random_xy_dataset": JaxRandomXYDataset}, dataset_map
            ),
            "measure": ChainMap[str, type[Measure]](
                {"regression_measure": JaxRegressionMeasure}, measure_map
            ),
            "dataloader": {
                "supervised_data_loader": partial(
                    SupervisedDataLoader, collate_fn=_collate_rows
                ),
                "unsupervised_data_loader": partial(
                    UnsupervisedDataLoader, collate_fn=_collate_rows
                ),
            },
        }

    def _construct_objective(
        self, field: str, component: Component, run: TrainRunConfig
    ) -> Any:
        import optax
        from jax import numpy as jnp

        from trainlib.backends.jax.session import jax_rngs

        registry = self.registries[field]
        if field == "estimator":
            return construct_component(
                component, registry, field, rngs=jax_rngs(run["seed"])
            )
        if field == "optimizer":
            description = cast(
                Component, component["kwargs"].get("transformation")
            )
            factories = {
                "adam": optax.adam,
                "adamw": optax.adamw,
                "sgd": optax.sgd,
            }
            _prepare_component(description, factories, "Optax transformation")
            transformation = construct_component(
                description, factories, "Optax transformation"
            )
            return construct_component(
                component, registry, field, transformation=transformation
            )
        criteria = {
            "squared_error": optax.squared_error,
            "huber_loss": optax.huber_loss,
            "square": jnp.square,
        }
        return construct_component(component, registry, field, criteria)

    def build_trainer(self, **kwargs: Any) -> Trainer:
        from trainlib.backends.jax.trainer import JaxTrainer

        jit_batch = self.config.get("jit_batch", False)
        if not isinstance(jit_batch, bool):
            raise ValueError("jit_batch must be a boolean")
        return JaxTrainer(**kwargs, jit_batch=jit_batch)
