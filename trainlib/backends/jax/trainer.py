"""Backend orchestration for NNX/Optax training."""

import pickle
from copy import deepcopy
from typing import Any
from pathlib import Path
from contextlib import contextmanager
from collections.abc import Mapping, Generator

import jax
import numpy as np
from jax import Array
from flax import nnx

from trainlib.loss import Loss, LossStage
from trainlib.channel import Channel
from trainlib.measure import Measure
from trainlib.trainer import Trainer
from trainlib.reporter import Reporter
from trainlib.objective import ObjectiveData
from trainlib.optimizer import Optimizer
from trainlib.utils.artifacts import write_bytes
from trainlib.backends.jax.estimator import JaxEstimator


class JaxTrainer[D: ObjectiveData, E: JaxEstimator, I, O](
    Trainer[D, E, I, O, Array, nnx.Optimizer]
):
    """Specialized ``jax``-based ``Trainer``.

    Note that compute flows run eagerly unless ``jit_batch`` is enabled.
    Reporting and finite-value checks are then configured to run afterward on
    the host device.

    Note: trainable variables from loss may need attention in order to factor
    their graph explicitly into differentiation.
    """

    checkpoint_suffix = ".pkl"

    def __init__(
        self,
        estimator: E,
        optimizer: Optimizer[E, Loss[D, E, Array], nnx.Optimizer],
        loss: Loss[D, E, Array],
        val_loss: Loss[D, E, Array] | None = None,
        measures: Mapping[type[Channel[O, Any]], Measure[D, E, O, []]]
        | None = None,
        reporter: Reporter[D, O] | None = None,
        device: str = "cpu",
        chkpt_dir: str | Path = "chkpt/",
        *,
        jit_batch: bool = False,
    ) -> None:
        """Instantiate a ``JaxTrainer`` instance.

        With ``jit_batch`` enabled, ``nnx.jit`` will be used to compile the
        shared batch flow (provided the given losses are hashable and have
        static configuration). Both modes use the same stage hooks and report
        after the entire loss/optimization sequence completes.
        """
        super().__init__(
            estimator,
            optimizer,
            loss,
            val_loss=val_loss,
            reporter=reporter,
            device=device,
            chkpt_dir=chkpt_dir,
            measures=measures,
        )

        if jit_batch:
            self._compile_batch_flow()

    def _compile_batch_flow(self) -> None:
        """Compile the batch flow for graph losses and optimizer updates."""
        flow = type(self)._execute_flow
        graph_flow = nnx.jit(flow, static_argnames=("train",))
        static_flow = nnx.jit(flow, static_argnames=("objective", "train"))

        def execute(
            batch_data: D,
            estimator: E,
            objective: Loss[D, E, Array],
            components: tuple[nnx.Optimizer, ...],
            *,
            train: bool,
        ) -> tuple[Array, ...]:
            run = (
                graph_flow
                if isinstance(objective, nnx.Module)
                else static_flow
            )
            return run(
                batch_data, estimator, objective, components, train=train
            )

        self._batch_flow = execute

    def _loss_nodes(self) -> dict[str, nnx.Module]:
        return {
            name: loss
            for name, loss in (
                ("loss", self.loss),
                ("val_loss", self.val_loss),
            )
            if isinstance(loss, nnx.Module)
        }

    def _nodes(self) -> dict[str, nnx.Module]:
        """Collect registered state."""
        return {"estimator": self.estimator, **self._loss_nodes()}

    def _prepare(self) -> None:
        platform, separator, index = self.device.partition(":")
        platform = "gpu" if platform == "cuda" else platform
        devices = jax.devices(platform)
        position = int(index) if separator else 0
        if position < 0 or position >= len(devices):
            raise ValueError(f"Unavailable JAX device: {self.device}")

        self._device = devices[position]
        self.device = f"{platform}:{position}"
        if isinstance(self.loss, nnx.Module) and jax.tree.leaves(
            nnx.state(self.loss, nnx.Param)
        ):
            raise ValueError(
                "JaxTrainer does not yet optimize loss-owned parameters"
            )

        nodes = self._nodes()
        nnx.update(nodes, jax.device_put(nnx.state(nodes), self._device))
        self.optimizer.bind(self.estimator, self.loss)
        components = self.optimizer.components
        nnx.update(
            components, jax.device_put(nnx.state(components), self._device)
        )

    def _prepare_batch(self, data: D) -> D:
        def place(value):
            if isinstance(
                value, (Array, np.ndarray, np.number, int, float, bool)
            ):
                return jax.device_put(value, self._device)
            return value

        return jax.tree.map(place, data)

    @contextmanager
    def _execution_context(self, *, training: bool) -> Generator[None]:
        modules = self._nodes()
        if self.val_loss is self.loss:
            modules.pop("val_loss", None)
        for module in modules.values():
            if training:
                module.train()
            else:
                module.eval()
        with jax.default_device(self._device):
            yield

    def _validate_loss_value(self, value: Array) -> None:
        if value.ndim != 0 or not np.isfinite(np.asarray(value)).item():
            raise ValueError("Loss must produce a finite scalar JAX array")

    # ty doesn't recognize an equivalent TypeVarTuple signature for LossStage.
    # That is, the provided LossStage type specialization is consistent with
    # the Trainer specialization, but ty incorrectly flags variadic overrides.
    @staticmethod
    def _train_batch[**P, *Q](  # ty: ignore[incompatible-method-override]
        batch_data: D,
        estimator: E,
        components: tuple[nnx.Optimizer, ...],
        loss_stage: LossStage[D, E, Array, P, *Q],
        stage_index: int,
        /,
        *aux_args: P.args,
        **aux_kwargs: P.kwargs,
    ) -> tuple[Array, *Q]:
        component = components[stage_index]

        def evaluate(model):
            result = loss_stage(batch_data, model, *aux_args, **aux_kwargs)
            return result[0], result[1:]

        differentiate = nnx.value_and_grad(
            evaluate,
            argnums=nnx.DiffState(0, component.wrt),
            has_aux=True,
        )
        (value, outputs), gradients = differentiate(estimator)
        component.update(estimator, gradients)

        return (value, *outputs)

    @staticmethod
    def _eval_batch[**P, *Q](  # ty: ignore[incompatible-method-override]
        batch_data: D,
        estimator: E,
        components: tuple[nnx.Optimizer, ...],
        loss_stage: LossStage[D, E, Array, P, *Q],
        stage_index: int,
        /,
        *aux_args: P.args,
        **aux_kwargs: P.kwargs,
    ) -> tuple[Array, *Q]:
        del components, stage_index
        return loss_stage(batch_data, estimator, *aux_args, **aux_kwargs)

    def _checkpoint_nodes(self) -> dict[str, Any]:
        return dict(self._nodes(), optimizers=self.optimizer.components)

    def _capture_state(self) -> dict[str, Any]:
        """Capture registered variables, including RNG and optimizer state."""
        nodes = self._checkpoint_nodes()
        return {
            "variables": deepcopy(jax.device_get(nnx.state(nodes))),
            "nodes": tuple(nodes),
            "shared_val_loss": self.val_loss is self.loss,
            "optimizer_count": len(self.optimizer.components),
            "measure_channels": tuple(
                channel.name for channel in self.measures
            ),
        }

    def _restore_state(self, state: dict[str, Any]) -> None:
        nodes = self._checkpoint_nodes()
        if (
            state["measure_channels"]
            != tuple(channel.name for channel in self.measures)
            or state["nodes"] != tuple(nodes)
            or state["shared_val_loss"] != (self.val_loss is self.loss)
            or state["optimizer_count"] != len(self.optimizer.components)
        ):
            raise ValueError(
                "Checkpoint component configuration differs from Trainer"
            )

        variables = jax.device_put(deepcopy(state["variables"]), self._device)
        nnx.update(nodes, variables)

    def _write_checkpoint(
        self, path: Path, checkpoint: dict[str, Any]
    ) -> None:
        """Write a restorable checkpoint to disk."""
        write_bytes(
            path, pickle.dumps(checkpoint, protocol=pickle.HIGHEST_PROTOCOL)
        )

    def _read_checkpoint(self, path: Path) -> dict[str, Any]:
        """Load a local checkpoint."""
        return pickle.loads(path.read_bytes())
