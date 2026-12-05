"""Core interface for training ``Estimators`` with ``Datasets``."""

import logging
from io import BytesIO
from copy import deepcopy
from typing import Any
from pathlib import Path
from itertools import chain
from contextlib import contextmanager
from collections.abc import Mapping, Generator

import torch
from torch import nn, cuda, Tensor
from torch.optim import Optimizer as TorchOptimizerComp

from trainlib.loss import Loss, LossStage
from trainlib.channel import Channel
from trainlib.measure import Measure
from trainlib.trainer import Trainer
from trainlib.reporter import Reporter
from trainlib.objective import ObjectiveData
from trainlib.optimizer import Optimizer
from trainlib.utils.artifacts import write_bytes
from trainlib.backends.torch.loss import TorchLoss
from trainlib.backends.torch.session import ensure_same_device
from trainlib.backends.torch.reporter import TorchReporter
from trainlib.backends.torch.estimator import TorchEstimator

logger: logging.Logger = logging.getLogger(__name__)


class TorchTrainer[I, E: TorchEstimator, D: ObjectiveData, O](
    Trainer[I, E, D, Tensor, O, TorchOptimizerComp]
):
    """Specialized torch trainer."""

    checkpoint_suffix = ".pth"

    def __init__(
        self,
        estimator: E,
        optimizer: Optimizer[E, Loss[E, D, Tensor], TorchOptimizerComp],
        loss: Loss[E, D, Tensor],
        val_loss: Loss[E, D, Tensor] | None = None,
        measures: Mapping[type[Channel[O, Any]], Measure[E, D, O, []]]
        | None = None,
        reporter: Reporter[D, O] | None = None,
        device: str = "cpu",
        chkpt_dir: str | Path = "chkpt/",
        tblog_dir: str | Path = "tblog/",
        trace_graph: bool = False,
    ) -> None:
        """Initialize TorchTrainer instance.

        Parameters:
            estimator: ``Estimator`` model object
            optimizer: ``Optimizer`` policy
            loss: ``Loss`` objective for estimator training
            val_loss: optional separate objective for model selection
            measures: auxiliary observations keyed by recording channel
            reporter: live reporting policy. Defaults to console, progress,
                and TensorBoard reporting
            device: device on which to carry out training (defaults to CPU)
            chkpt_dir: directory to write model checkpoints
            tblog_dir: TensorBoard directory for the default Reporter
            trace_graph: whether the default Reporter traces model output
        """
        if reporter is None:
            reporter = TorchReporter(
                tblog_dir=tblog_dir, trace_graph=trace_graph
            )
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

    def _loss_modules(self) -> dict[str, nn.Module]:
        """Collect the module state owned by the losses."""
        return {
            name: loss.modules
            for name, loss in (
                ("loss", self.loss),
                ("val_loss", self.val_loss),
            )
            if isinstance(loss, TorchLoss)
        }

    def _check_bound_device(
        self, device: torch.device, loss_module: nn.Module | None
    ) -> None:
        """Check a reused optimizer and its training modules before placement."""
        parameters = (
            parameter
            for component in self.optimizer.components
            for group in component.param_groups
            for parameter in group["params"]
        )
        modules = [self.estimator]
        if loss_module is not None:
            modules.append(loss_module)
        module_tensors = chain.from_iterable(
            chain(module.parameters(), module.buffers()) for module in modules
        )
        tensors = chain(parameters, module_tensors)
        if any(tensor.device != device for tensor in tensors):
            raise ValueError(
                "Cannot relocate a bound optimizer. "
                "Construct a new optimizer wrapper."
            )

    def _prepare(self) -> None:
        """Place modules before constructing native optimizer components."""
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("Device must be a non-empty string")

        device = torch.device(self.device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", cuda.current_device())
        elif device.type == "cpu":
            device = torch.device("cpu")
        self.device = str(device)

        modules = self._loss_modules()
        loss_module = modules.get("loss")
        if self.optimizer.binding is None:
            self.estimator.to(device)
            if loss_module is not None:
                loss_module.to(device)
        else:
            self._check_bound_device(device, loss_module)

        val_module = modules.get("val_loss")
        if val_module is not None and val_module is not loss_module:
            val_module.to(device)
        self.optimizer.bind(self.estimator, self.loss)
        self._report_device(device)

    def _report_device(self, device: torch.device) -> None:
        """Report capacity for the device selected by this trainer."""
        logger.info(f"> Trainer device: {device}")
        if device.type != "cuda":
            return

        properties = cuda.get_device_properties(device)
        gb = 1024**3
        logger.info(f"| > CUDA devices: {cuda.device_count()}")
        logger.info(f"| > Device name: {properties.name}")
        logger.info(f"| > Capability: {cuda.get_device_capability(device)}")
        logger.info(f"| > Memory total: {properties.total_memory / gb:.2f}GB")
        reserved = cuda.memory_reserved(device) / gb
        allocated = cuda.memory_allocated(device) / gb
        logger.info(f"| > Memory reserved: {reserved:.2f}GB")
        logger.info(f"| > Memory allocated: {allocated:.2f}GB")

    def _prepare_batch(self, data: D) -> D:
        return ensure_same_device(data, self.device)

    @contextmanager
    def _execution_context(self, *, training: bool) -> Generator[None]:
        """Set module modes and scope autograd through the whole epoch."""
        self.estimator.train(training)
        loss, val_loss = self.loss, self.val_loss
        if isinstance(loss, TorchLoss):
            loss.train(training)
        if val_loss is not loss and isinstance(val_loss, TorchLoss):
            val_loss.train(training)

        with torch.set_grad_enabled(training):
            yield

    def _validate_loss_value(self, value: Tensor) -> None:
        if value.ndim != 0 or not torch.isfinite(value).item():
            raise ValueError("Loss must yield a finite scalar tensor")

    # ty doesn't recognize an equivalent TypeVarTuple signature for LossStage.
    # That is, the provided LossStage type specialization is consistent with
    # the Trainer specialization, but ty incorrectly flags variadic overrides.
    @staticmethod
    def _train_batch[**P, *Q](  # ty: ignore[incompatible-method-override]
        estimator: E,
        components: tuple[TorchOptimizerComp, ...],
        loss_stage: LossStage[E, D, Tensor, P, *Q],
        batch_data: D,
        stage_index: int,
        /,
        *aux_args: P.args,
        **aux_kwargs: P.kwargs,
    ) -> tuple[Tensor, *Q]:
        optimizer_comp = components[stage_index]
        optimizer_comp.zero_grad()
        result = loss_stage(estimator, batch_data, *aux_args, **aux_kwargs)
        result[0].backward()
        optimizer_comp.step()
        return result

    @staticmethod
    def _eval_batch[**P, *Q](  # ty: ignore[incompatible-method-override]
        estimator: E,
        components: tuple[TorchOptimizerComp, ...],
        loss_stage: LossStage[E, D, Tensor, P, *Q],
        batch_data: D,
        stage_index: int,
        /,
        *aux_args: P.args,
        **aux_kwargs: P.kwargs,
    ) -> tuple[Tensor, *Q]:
        del components, stage_index
        return loss_stage(estimator, batch_data, *aux_args, **aux_kwargs)

    def _capture_state(self) -> dict[str, Any]:
        """Collect state from PyTorch-specific components."""
        modules = self._loss_modules()
        state: dict[str, Any] = {
            "estimator": self.estimator.state_dict(),
            "shared_val_loss": self.val_loss is self.loss,
            "optimizers": [o.state_dict() for o in self.optimizer.components],
        }
        state["modules"] = {
            name: module.state_dict() for name, module in modules.items()
        }
        state["measure_channels"] = tuple(
            channel.name for channel in self.measures
        )
        return deepcopy(state)

    def _restore_state(self, state: dict[str, Any]) -> None:
        """Restore state to PyTorch-specific components."""
        if state["shared_val_loss"] != (self.val_loss is self.loss):
            raise ValueError(
                "Checkpoint validation-loss sharing differs from Trainer"
            )

        modules = self._loss_modules()
        if set(state["modules"]) != set(modules):
            raise ValueError(
                "Checkpoint objective modules differ from Trainer"
            )
        channels = tuple(channel.name for channel in self.measures)
        if state["measure_channels"] != channels:
            raise ValueError("Checkpoint measure channels differ from Trainer")

        if len(state["optimizers"]) != len(self.optimizer.components):
            raise ValueError("Checkpoint optimizer count differs from Trainer")

        # Optimizer.load_state_dict can retain tensors from the supplied state.
        state = deepcopy(state)
        self.estimator.load_state_dict(state["estimator"])
        for name, module in modules.items():
            module.load_state_dict(state["modules"][name])

        optimizer_states = zip(
            self.optimizer.components, state["optimizers"], strict=True
        )
        for optimizer, saved in optimizer_states:
            optimizer.load_state_dict(saved)

    def _write_checkpoint(
        self, path: Path, checkpoint: dict[str, Any]
    ) -> None:
        buffer = BytesIO()
        torch.save(checkpoint, buffer)
        write_bytes(path, buffer.getvalue())

    def _read_checkpoint(self, path: Path) -> dict[str, Any]:
        return torch.load(path, map_location=self.device, weights_only=True)
