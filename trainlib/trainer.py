"""Core interface for training ``Estimators`` with ``Datasets``."""

import os
import math
import time
import logging
from io import BytesIO
from copy import deepcopy
from typing import Any
from pathlib import Path
from collections.abc import Mapping

import torch
from torch import cuda, Tensor
from torch.utils.tensorboard import SummaryWriter

from trainlib.loss import Loss
from trainlib.record import RecordIndex
from trainlib.channel import Channel
from trainlib.measure import Measure, TorchMeasure
from trainlib.channels import (
    LossChannel,
    DurationChannel,
)
from trainlib.reporter import Reporter, ReportingSession
from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveData
from trainlib.optimizer import Optimizer
from trainlib.dataloader import DataLoader
from trainlib.utils.session import ensure_same_device
from trainlib.utils.artifacts import write_bytes

logger: logging.Logger = logging.getLogger(__name__)


class Trainer[I, D: ObjectiveData, O]:
    """Training interface for optimizing parameters of ``Estimators``.

    The ``Trainer`` primarily servers as a *generic orchestrator of
    objectives*. Compatible objective-wise constructs like ``Estimator``,
    ``Loss``, ``Optimizer``, ``DataLoader``, ``Plotter``, ``Reporter``, etc,
    all coalesce here, collectively representing a highly configurable class of
    model training and reporting pipelines.

    This class is generic to a dataset item type ``I`` and an objective kwarg
    type ``D``. These are the two primary components ``Trainer`` objects need
    to coordinate: they ultimately rely on a provided map to ensure data items
    (type ``I``) from a dataset are appropriately routed as inputs to key
    estimator methods (namely ``forward()``) and ``Loss`` operators, which
    should generally be coordinated around the same object type and accept
    arguments of shape ``D``.

    O is the auxiliary Measure return type, retained unchanged on its channel.
    Loss statistics, durations and observations use the same record index;
    checkpoint selection still uses the objective's numeric convergence loss.
    """

    def __init__(
        self,
        estimator: Estimator[D],
        optimizer: Optimizer[D],
        loss: Loss[D],
        val_loss: Loss[D] | None = None,
        measure: Measure[D, O] | None = None,
        reporter: Reporter[D, O] | None = None,
        device: str = "cpu",
        chkpt_dir: str | Path = "chkpt/",
        tblog_dir: str | Path = "tblog/",
        trace_graph: bool = False,
        *,
        measure_channel: type[Channel[O, Any]] | None = None,
    ) -> None:
        """Initialize Trainer instance.

        Parameters:
            estimator: ``Estimator`` model object
            optimizer: ``Optimizer`` policy
            loss: ``Loss`` objective for estimator training
            val_loss: optional separate objective for model selection
            measure: optional estimator performance measurements to record
                during train
            measure_channel: channel for Measure observations; provide both
                measure and measure_channel, or neither
            reporter: live reporting policy. Defaults to console, progress,
                and TensorBoard reporting
            device: device on which to carry out training (defaults to CPU)
            chkpt_dir: directory to write model checkpoints
            tblog_dir: TensorBoard directory for the default Reporter
            trace_graph: whether the default Reporter traces model output
        """
        if (measure is None) != (measure_channel is None):
            raise ValueError("Provide measure and measure_channel together")
        if not isinstance(device, str) or not device:
            raise ValueError("Device must be a non-empty string")

        self.measure_channel = measure_channel
        self.record_index = RecordIndex(
            channels=(LossChannel, DurationChannel)
        )
        if measure_channel is not None:
            self.record_index.register(measure_channel)

        self.device = device

        logger.info(f"> Trainer device: {self.device}")
        if self.device.startswith("cuda"):
            if torch.cuda.is_available():
                # extra cuda details
                logger.info(f"| > {cuda.device_count()=}")
                logger.info(f"| > {cuda.current_device()=}")
                logger.info(f"| > {cuda.get_device_name()=}")
                logger.info(f"| > {cuda.get_device_capability()=}")

                # memory info (in GB)
                gb = 1024**3
                memory_allocated = cuda.memory_allocated() / gb
                memory_reserved = cuda.memory_reserved() / gb
                memory_total = cuda.get_device_properties(0).total_memory / gb

                logger.info("| > CUDA memory:")
                logger.info(f"| >   {memory_total=:.2f}GB")
                logger.info(f"| >   {memory_reserved=:.2f}GB")
                logger.info(f"| >   {memory_allocated=:.2f}GB")
            else:
                logger.warning("| > CUDA device specified but not available")
        else:
            logger.info(
                f"| > Using {self.device} device - no additional device info"
            )

        # before moving estimator/loss, check that the provided optimizer
        # wasn't already used with these objects on another device
        optimizer.validate_binding(estimator, loss, device=self.device)

        self.estimator = estimator
        self.estimator.to(self.device)

        self.loss = loss.bind(self.estimator).to(self.device)
        self.val_loss = (
            val_loss.bind(self.estimator).to(self.device)
            if val_loss is not None
            else self.loss
        )

        self.optimizer = optimizer.bind(self.estimator, loss=self.loss)

        self.trace_graph = trace_graph
        self.measure = measure
        if self.measure is not None:
            # connect up the trainer's estimator
            self.measure.bind(self.estimator)

            if isinstance(self.measure, TorchMeasure):
                self.measure.to(self.device)

        self.chkpt_dir = Path(chkpt_dir).resolve()
        self.tblog_dir = Path(tblog_dir).resolve()

        if reporter is None:
            self.reporter = Reporter(
                tblog_dir=self.tblog_dir, trace_graph=self.trace_graph
            )
        else:
            self.reporter = reporter

        self.reset()

    def reset(self, keep_history: bool = False) -> None:
        """Reset tracking parameters for the primary training loop.

        Parameters:
            keep_history: whether to preserve core state variables tracking
                best model/loss/optimizers seen during previous training
                sessions. By default (``keep_history=False``), all tracked
                state variables are fully reset, meaning subsequent ``train()``
                calls will effectively treat the current (possibly already
                trained) estimator as if it were a new model starting point. In
                other words, best model/loss states are only tracked from there
                on out.

                If set to ``True``, existing state tracking variables are left
                untouched, but the stagnant epoch counter is reset. This allows
                subsequent ``train()`` calls to "resume" with a refreshed
                tolerance for unchanging model performance without wiping
                session history.
        """
        self._stagnant_epochs = 0

        if not keep_history:
            self._epoch: int = 0

            self._conv_loss = float("inf")
            self._best_conv_loss = float("inf")
            self._best_conv_epoch = 0
            self._best_state: dict[str, Any] | None = None

    @staticmethod
    def _loss_statistics(
        objective: Loss[D],
        value: Tensor,
        term_idx: int,
        batch_kwargs: D,
    ) -> tuple[float, float]:
        """Collect and check a loss term's reporting statistics.

        This method just invokes ``.reporting_statistics()`` for the provided
        ``Loss``, which returns an aggregate value and a normalization factor
        as defined by the ``Loss`` class. Additional sanity checks (finite
        values) are performed on these values before returning to the outer
        training loop (where this gets called).
        """
        if (
            not isinstance(value, Tensor)
            or value.ndim != 0
            or not torch.isfinite(value).item()
        ):
            raise ValueError("Loss must yield finite scalar tensors")

        total, weight = objective.reporting_statistics(
            value, term_idx, batch_kwargs
        )
        if (
            not math.isfinite(total)
            or not math.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError(
                "Loss reporting needs a finite numerator"
                " and positive finite denominator."
            )

        return total, weight

    def _train_epoch(
        self,
        loader: DataLoader[Any, D],
        reporting: ReportingSession[D, O] | None = None,
    ) -> list[float]:
        """Train the estimator for a single epoch."""
        loss_sums = []
        loss_weights = []

        self.estimator.train()
        self.loss.train()

        if reporting is not None:
            reporting.start_phase("opt", "train", self._epoch)

        for batch_kwargs in loader:
            batch_kwargs = ensure_same_device(batch_kwargs, self.device)
            loss_terms = self.loss(batch_kwargs)
            updates = zip(loss_terms, self.optimizer.components, strict=True)

            for term_idx, (loss_term, optimizer_comp) in enumerate(updates):
                if len(loss_sums) <= term_idx:
                    loss_sums.append(0.0)
                    loss_weights.append(0.0)

                # collect standardized loss aggregate and normalization factor
                total, weight = self._loss_statistics(
                    self.loss, loss_term, term_idx, batch_kwargs
                )
                loss_sums[term_idx] += total
                loss_weights[term_idx] += weight

                optimizer_comp.zero_grad()
                loss_term.backward()
                optimizer_comp.step()

            if not loss_sums:
                raise ValueError("Loss must yield at least one scalar")

            # compute running average loss using aggregated sums and weights
            # (further averaging over loss terms if multi-loss)
            loss_avg = sum(
                ls / lw for ls, lw in zip(loss_sums, loss_weights, strict=True)
            ) / len(loss_sums)

            if reporting is not None:
                reporting.advance(loss_avg)

        if not loss_sums:
            raise ValueError(
                "Training loader must contain batches and loss terms"
            )

        # step estimator hyperparam schedules
        self.estimator.epoch_step()

        # compute final normalized loss terms
        avg_losses = [
            ls / lw for ls, lw in zip(loss_sums, loss_weights, strict=True)
        ]

        return avg_losses

    @torch.no_grad()
    def _eval_epoch(
        self,
        loader: DataLoader[Any, D],
        label: str,
        reporting: ReportingSession[D, O] | None = None,
        *,
        session: str | None = None,
        epoch: int | None = None,
    ) -> tuple[float, ...]:
        """Evaluate the estimator over a single epoch.

        This method is the evaluation analog to ``_train_epoch()``. While both
        methods share the same core loss computation flow, this method does not
        perform parameter updates and instead focuses on providing reporting
        logic.

        This method directly uses the reporting numerators (aggregated term)
        and denominators (normalization factor) supplied by loss flows via
        their ``.reporting_statistics()``. The corresponding weighted ratio is
        used for epoch losses and scalar records.
        """
        loss_sums = []
        loss_weights = []

        stage_count = None
        objective = self.loss if label == "train" else self.val_loss
        epoch = self._epoch if epoch is None else epoch

        self.estimator.eval()
        objective.eval()
        if isinstance(self.measure, TorchMeasure):
            self.measure.eval()

        if reporting is not None:
            reporting.start_phase("eval", label, epoch)

        for batch_idx, batch_kwargs in enumerate(loader):
            batch_kwargs = ensure_same_device(batch_kwargs, self.device)
            loss_terms = objective(batch_kwargs)

            if reporting is not None and batch_idx == 0:
                reporting.trace(self.estimator, batch_kwargs)

            loss_items = []
            for term_idx, loss_term in enumerate(loss_terms):
                if len(loss_sums) <= term_idx:
                    loss_sums.append(0.0)
                    loss_weights.append(0.0)

                total, weight = self._loss_statistics(
                    objective, loss_term, term_idx, batch_kwargs
                )
                loss_sums[term_idx] += total
                loss_weights[term_idx] += weight
                loss_items.append((total, weight))

            if not loss_sums:
                raise ValueError("Loss must yield at least one scalar")

            # set loop loss to running average (reducing if multi-loss)
            loss_avg = sum(
                ls / lw for ls, lw in zip(loss_sums, loss_weights, strict=True)
            ) / len(loss_sums)

            if reporting is not None:
                reporting.advance(loss_avg)

            # log individual loss terms after each batch
            if not loss_items or (
                stage_count is not None and len(loss_items) != stage_count
            ):
                raise ValueError(
                    "Loss must yield a consistent nonzero number of terms"
                )

            stage_count = len(loss_items)
            self.log_record(
                LossChannel,
                tuple(loss_items),
                group=label,
                batch=batch_idx,
                session=session,
                epoch=epoch,
            )

            # log records for batch
            if self.measure is not None:
                assert self.measure_channel is not None
                observation = self.measure(batch_kwargs)
                self.log_record(
                    self.measure_channel,
                    observation,
                    group=label,
                    batch=batch_idx,
                    session=session,
                    epoch=epoch,
                )

        if not loss_sums:
            raise ValueError(f"Evaluation loader {label!r} is empty")

        return tuple(
            ls / lw for ls, lw in zip(loss_sums, loss_weights, strict=True)
        )

    def _eval_loaders(
        self,
        train_loader: DataLoader[Any, D],
        val_loader: DataLoader[Any, D] | None = None,
        aux_loaders: Mapping[str, DataLoader[Any, D]] | None = None,
        reporting: ReportingSession[D, O] | None = None,
    ) -> tuple[
        tuple[float, ...],
        tuple[float, ...] | None,
        Mapping[str, tuple[float, ...]] | None,
    ]:
        """Evaluate estimator over each provided dataloader.

        This method records evaluated losses and Measure observations for
        train/validation/auxiliary data inside ``train()``. Live output logging
        is left to the optional reporting session.

        .. admonition:: On epoch counting

            Epoch counts start at 0 to allow for a sensible place to benchmark
            the initial (potentially untrained/pre-trained) model before any
            training data is seen. In the train loop, we increment the epoch
            immediately, and all logging happens under the epoch value that's
            set at the start of the iteration (rather than incrementing at the
            end). Before beginning an additional training iteration, the
            convergence condition in the ``while`` is effectively checking what
            happened during the last epoch (the counter has not yet been
            incremented); if no convergence, we begin again. (This is only
            being noted because the epoch counting was previously quite
            different: indexing started at ``1``, we incremented at the end of
            the loop, and we didn't evaluate the model before the loop began.
            This affects how we interpret plots and TensorBoard records, for
            instance, so it's useful to spell out the approach clearly
            somewhere given the many possible design choices here.)
        """
        train_loss = self._eval_epoch(train_loader, "train", reporting)

        val_loss = None
        if val_loader is not None:
            val_loss = self._eval_epoch(val_loader, "val", reporting)

        aux_losses = None
        if aux_loaders is not None:
            aux_losses = {
                name: self._eval_epoch(aux_loader, name, reporting)
                for name, aux_loader in aux_loaders.items()
            }

        return train_loss, val_loss, aux_losses

    def train(
        self,
        train_loader: DataLoader[Any, D],
        val_loader: DataLoader[Any, D] | None = None,
        aux_loaders: Mapping[str, DataLoader[Any, D]] | None = None,
        *,
        final_loaders: Mapping[str, DataLoader[Any, D]] | None = None,
        max_epochs: int = 10,
        stop_after_epochs: int = 5,
        summarize_every: int = 1,
        chkpt_every: int = 1,
        session_name: str | None = None,
        summary_writer: SummaryWriter | None = None,
        restore_best: bool = True,
    ) -> Estimator[D]:
        """Run the training pipeline.

        .. admonition:: On session management

            This method works around an implicit notion of training sessions.
            Estimators are set during instantiation and effectively coupled
            with ``Trainer`` instances, but datasets can be supplied
            dynamically here. One can, for instance, run under one condition
            (specific dataset, number of epochs, etc), then resume later under
            another. Relevant details persist across calls: the estimator is
            still attached, best val scores stowed, current epoch tracked. By
            default, new ``session_names`` are always generated, but you can
            write to the same TB location if you provide the same
            ``session_name`` across calls; that's about as close to a direct
            training resume as you could want.

            If restarting training on new datasets, including short
            fine-tuning on training-plus-validation data, it's often sensible
            to call ``.reset()`` between ``.train()`` calls. While the same
            estimator will be used, tracked variables will be wiped; subsequent
            model updates take place under a fresh epoch, no val losses, and
            can be logged under a separate TB session. This is the general
            approach to "piecemeal" training, i.e., incremental model updates
            under varying conditions (often just data changes).

        .. warning::

            Validation convergence when there are multiple/composite losses may
            be ambiguous. These are cases where certain parameter sets are
            optimized independently; the sum over these losses may not reflect
            expected or consistent behavior. For instance, we may record a low
            cumulative loss early with a small 1st loss and moderate 2nd loss,
            while later encountering a moderate 1st lost and small 2nd loss. We
            might prefer the latter case, while ``_converged()`` will stick to
            the former -- we need to consider possible weighting across losses,
            or storing possibly several best models (e.g., for each loss, the
            model that scores best, plus the one scoring best cumulatively,
            etc).

        Parameters:
            train_loader: training data mapped to objective kwargs
            val_loader: optional validation data for convergence selection
            aux_loaders: named additional data evaluated each epoch; names
                must differ from train and val
            final_loaders: named data freshly evaluated after model selection,
                recorded under session final at the selected epoch. Overlap
                with monitored datasets intentionally requests reevaluation.
                The train label uses loss; all other labels use val_loss.
            summarize_every: completed epochs between reporting summaries
            max_epochs: maximum number of training epochs
            stop_after_epochs: number of epochs with stagnant validation losses
                to allow before early stopping.
            chkpt_every: how often model checkpoints should be saved
            session_name: name for checkpoint and reporting output
            summary_writer: TensorBoard writer to use for event recording. If
                explicitly provided, writer is assumed to be externally managed
                is only flushed on exit (not closed).
            restore_best: whether to restore the best recorded estimator and
                optimizer parameters before returning. This is enabled by
                default; returned models will be those which attained the
                lowest convergence loss during the training session (where
                "convergence loss" is the validation loss when one is
                specified, otherwise the training loss is used).
        """
        if (
            max_epochs < 0
            or stop_after_epochs < 1
            or summarize_every < 1
            or chkpt_every < 1
        ):
            raise ValueError(
                "Require nonnegative max_epochs and positive"
                "patience/reporting intervals"
            )

        named_loaders = (
            ("aux_loaders", aux_loaders),
            ("final_loaders", final_loaders),
        )
        for name, loaders in named_loaders:
            if loaders is not None and (
                not isinstance(loaders, Mapping)
                or any(
                    not isinstance(label, str) or not label
                    for label in loaders
                )
            ):
                raise ValueError(f"{name} must map non-empty names to loaders")

        if aux_loaders and {"train", "val"}.intersection(aux_loaders):
            raise ValueError("Auxiliary loader names cannot be train or val")
        if final_loaders and session_name == "final":
            raise ValueError(
                "Training session name final is reserved for final evaluation"
            )

        logger.info("> Begin train loop:")
        logger.info(f"| > loss: {self.loss}")
        logger.info(f"| > optimizer: {self.optimizer}")
        logger.info(f"| > {max_epochs=}")
        logger.info(f"| > {chkpt_every=}")
        logger.info(f"| > with device: {self.device}")
        logger.info(f"| > core count: {os.cpu_count()}")

        self._session_name = session_name or str(time.time_ns())

        with self.reporter.session(
            self._session_name,
            summary_writer=summary_writer,
            summarize_every=summarize_every,
            start_position=len(self.record_index),
            final_report=not bool(final_loaders),
        ) as reporting:
            reporting.training_started(
                self._epoch,
                max_epochs,
                stop_after_epochs,
                self._stagnant_epochs,
            )
            # evaluate model on dataloaders once before training starts
            train_loss, val_loss, *_ = self._eval_loaders(
                train_loader, val_loader, aux_loaders, reporting
            )

            conv_loss = val_loss if val_loss is not None else train_loss
            self._conv_loss = sum(conv_loss) / len(conv_loss)
            converged = self._converged(
                stop_after_epochs, count_stagnancy=False
            )

            while self._epoch < max_epochs and not converged:
                self._epoch += 1
                epoch_start_time = time.time()
                self._train_epoch(train_loader, reporting=reporting)
                epoch_end_time = time.time() - epoch_start_time
                self.log_record(DurationChannel, epoch_end_time, group="train")

                # while not all outputs of _eval_loaders may be used, the call
                # adds corresponding observations from the loaders to the index
                train_loss, val_loss, *_ = self._eval_loaders(
                    train_loader, val_loader, aux_loaders, reporting
                )

                # determine loss to use for measuring convergence
                conv_loss = val_loss if val_loss is not None else train_loss
                self._conv_loss = sum(conv_loss) / len(conv_loss)
                converged = self._converged(stop_after_epochs)

                reporting.epoch_completed(
                    self._epoch, self.record_index, self._stagnant_epochs
                )
                if self._epoch % chkpt_every == 0:
                    self.save_state()

            reporting.summarize(self._epoch, self.record_index)

            if restore_best:
                if self._best_state is None:
                    raise RuntimeError("No finite best state was recorded")
                self._restore_torch_state(self._best_state)

        if final_loaders:
            selected_epoch = self._epoch
            if restore_best:
                selected_epoch = self._best_conv_epoch

            with self.reporter.session(
                "final",
                summary_writer=summary_writer,
                start_position=len(self.record_index),
            ) as reporting:
                for name, loader in final_loaders.items():
                    self._eval_epoch(
                        loader,
                        name,
                        reporting,
                        session="final",
                        epoch=selected_epoch,
                    )
                reporting.summarize(selected_epoch, self.record_index)

        return self.estimator

    def _converged(
        self, stop_after_epochs: int, *, count_stagnancy: bool = True
    ) -> bool:
        """Check if the estimator has converged.

        This method looks at the current "convergence loss" (validation-based
        if a val set is provided to ``train()``, otherwise the training loss is
        used), checking if it's the best yet recorded, incrementing the
        stagnancy count if not. Convergence is asserted only if the number of
        stagnant epochs exceeds ``stop_after_epochs``.

        .. admonition:: Evaluation order

            Convergence losses are recorded before the first training update,
            so initial model states are appropriately benchmarked by the time
            ``_converged()`` is invoked.

            If resuming training on the same dataset, one might expect only to
            reset the stagnant epoch counter: you'll resume from the last
            epoch, estimator state, and best seen loss, while allowed
            ``stop_after_epochs`` more chances for better validation.

            If picking up training on a new dataset, even a training+validation
            setting, resetting the best seen loss and best model state is
            needed: you can't reliably compare the existing stats under new
            data. It's somewhat ambiguous whether ``epoch`` absolutely must be
            reset; you could continue logging metrics under the same named
            session. But best practices would suggest restarting the epoch
            count and have events logged under a new session heading when data
            change.
        """
        converged = False
        if not math.isfinite(self._conv_loss):
            raise ValueError("Convergence loss must be finite")

        if self._conv_loss < self._best_conv_loss:
            self._stagnant_epochs = 0
            self._best_conv_loss = self._conv_loss
            self._best_conv_epoch = self._epoch
            self._best_state = deepcopy(self._capture_torch_state())

        elif count_stagnancy:
            self._stagnant_epochs += 1

        if self._stagnant_epochs >= stop_after_epochs:
            converged = True

        return converged

    def log_record[V](
        self,
        channel: type[Channel[V, Any]],
        value: V,
        *,
        group: str,
        batch: int | None = None,
        session: str | None = None,
        epoch: int | None = None,
    ) -> None:
        """Record a channel value at the current or supplied session/epoch."""
        self.record_index.add(
            channel,
            value,
            session=self._session_name if session is None else session,
            group=group,
            epoch=self._epoch if epoch is None else epoch,
            batch=batch,
        )

    def _capture_torch_state(self) -> dict[str, Any]:
        """Collect state from PyTorch-specific components."""
        measure_state = None
        if isinstance(self.measure, TorchMeasure):
            measure_state = self.measure.modules.state_dict()
        optimizer_state = [o.state_dict() for o in self.optimizer.components]

        return {
            "estimator": self.estimator.state_dict(),
            "loss": self.loss.modules.state_dict(),
            "val_loss": self.val_loss.modules.state_dict(),
            "shared_val_loss": self.val_loss is self.loss,
            "measure": measure_state,
            "optimizers": optimizer_state,
        }

    def _restore_torch_state(self, state: dict[str, Any]) -> None:
        """Restore state to PyTorch-specific components."""
        if state["shared_val_loss"] != (self.val_loss is self.loss):
            raise ValueError(
                "Checkpoint validation-loss sharing differs from Trainer"
            )

        is_torch_measure = state["measure"] is not None
        if is_torch_measure != isinstance(self.measure, TorchMeasure):
            raise ValueError(
                "Checkpoint TorchMeasure configuration differs from Trainer"
            )

        if len(state["optimizers"]) != len(self.optimizer.components):
            raise ValueError("Checkpoint optimizer count differs from Trainer")

        self.estimator.load_state_dict(state["estimator"])
        self.loss.modules.load_state_dict(state["loss"])

        if self.val_loss is not self.loss:
            self.val_loss.modules.load_state_dict(state["val_loss"])
        if isinstance(self.measure, TorchMeasure):
            self.measure.modules.load_state_dict(state["measure"])

        optimizer_states = zip(
            self.optimizer.components, state["optimizers"], strict=True
        )
        for optimizer, saved in optimizer_states:
            optimizer.load_state_dict(saved)

    def save_state(self, path: str | Path | None = None) -> Path:
        """Checkpoint full objective state and return its path."""
        checkpoint = {
            "schema": 1,
            "state": self._capture_torch_state(),
            "epoch": self._epoch,
            "conv_loss": self._conv_loss,
            "best_conv_loss": self._best_conv_loss,
            "best_conv_epoch": self._best_conv_epoch,
            "stagnant_epochs": self._stagnant_epochs,
            "best_state": self._best_state,
        }
        model_class = self.estimator.__class__.__name__
        chkpt_name = f"m_{model_class}-e_{self._epoch}.pth"
        chkpt_path = (
            Path(path)
            if path is not None
            else Path(self.chkpt_dir, self._session_name, chkpt_name)
        )

        chkpt_path.parent.mkdir(parents=True, exist_ok=True)
        chkpt_buffer = BytesIO()
        torch.save(checkpoint, chkpt_buffer)
        write_bytes(chkpt_path, chkpt_buffer.getvalue())

        return chkpt_path

    def load_state(
        self, chkpt_dir: str | Path, epoch: int | None = None
    ) -> None:
        """Restore a checkpoint into already constructed compatible objects.

        When ``epoch`` is omitted, ``chkpt_dir`` is used as the checkpoint
        *file* itself.

        Note: reporting history is not captured or restored as part of
        checkpoint management.
        """
        model_class = self.estimator.__class__.__name__
        chkpt_path = (
            Path(chkpt_dir)
            if epoch is None
            else Path(chkpt_dir, f"m_{model_class}-e_{epoch}.pth")
        )
        saved = torch.load(
            chkpt_path, map_location=self.device, weights_only=True
        )

        if saved.get("schema") != 1:
            raise ValueError(
                "Expected a full Trainer checkpoint with schema 1"
            )

        self._restore_torch_state(saved["state"])
        self._epoch = saved["epoch"]
        self._conv_loss = saved["conv_loss"]
        self._best_conv_loss = saved["best_conv_loss"]
        self._best_conv_epoch = saved["best_conv_epoch"]
        self._stagnant_epochs = saved["stagnant_epochs"]
        self._best_state = saved["best_state"]
