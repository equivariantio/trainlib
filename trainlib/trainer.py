"""
Core interface for training ``Estimators`` with ``Datasets``
"""

import os
import math
import time
import logging
from io import BytesIO
from copy import deepcopy
from typing import Any
from pathlib import Path

import torch
from tqdm import tqdm
from torch import cuda, Tensor
from torch.utils.tensorboard import SummaryWriter

from trainlib.loss import Loss
from trainlib.measure import Measure, TorchMeasure
from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveKwargs
from trainlib.optimizer import Optimizer
from trainlib.dataloader import DataLoader
from trainlib.observation import Record, RecordIndex, ScalarRecord
from trainlib.utils.module import ModelWrapper
from trainlib.utils.session import ensure_same_device

logger: logging.Logger = logging.getLogger(__name__)


class Trainer[I, Kw: ObjectiveKwargs, O]:
    """
    Training interface for optimizing parameters of ``Estimators``.

    The ``Trainer`` primarily servers as a *generic orchestrator of
    objectives*. Compatible objective-wise constructs like ``Estimator``,
    ``Loss``, ``Optimizer``, ``DataLoader``, ``Plotter``, ``Reporter``, etc,
    all coalesce here, collectively representing a highly configurable class of
    model training and reporting pipelines.

    This class is generic to a dataset item type ``I`` and an objective kwarg
    type ``Kw``. These are the two primary components ``Trainer`` objects need
    to coordinate: they ultimately rely on a provided map to ensure data items
    (type ``I``) from a dataset are appropriately routed as inputs to key
    estimator methods (namely ``forward()``) and ``Loss`` operators, which
    should generally be coordinated around the same object type and accept
    arguments of shape ``Kw``.

    O is the auxiliary Measure return type, retained unchanged inside Record[O]
    for workflow-specific reporting and plotting. Scalar loss/event reporting
    and convergence selection continue to use their existing numeric path.
    """

    def __init__(
        self,
        estimator: Estimator[Kw],
        optimizer: Optimizer[Kw],
        loss: Loss[Kw],
        val_loss: Loss[Kw] | None = None,
        measure: Measure[Kw, O] | None = None,
        device: str | None = None,
        chkpt_dir: str = "chkpt/",
        tblog_dir: str = "tblog/",
        trace_graph: bool = False,
    ) -> None:
        """
        Parameters:
            estimator: ``Estimator`` model object
            optimizer: ``Optimizer`` policy
            loss: ``Loss`` objective for estimator training
            val_loss: optional separate objective for model selection
            measure: optional estimator performance measurements to record
                during train
            device: device on which to carry out training
            chkpt_dir: directory to write model checkpoints
            tblog_dir: directory to write TensorBoard logs
            trace_graph: whether to enable TensorBoard tracing for model output
        """

        self.device: str
        if device is None:
            self.device = "cuda" if cuda.is_available() else "cpu"
        else:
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
            logger.info("| > Using CPU device - no additional device info")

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

        self.measure = measure
        if self.measure is not None:
            self.measure.bind(self.estimator)
            if isinstance(self.measure, TorchMeasure):
                self.measure.to(self.device)

        self.trace_graph = trace_graph
        self.record_index: RecordIndex[Record[O] | ScalarRecord] = (
            RecordIndex()
        )

        self.chkpt_dir = Path(chkpt_dir).resolve()
        self.tblog_dir = Path(tblog_dir).resolve()

        self.reset()

    def reset(self, keep_history: bool = False) -> None:
        """
        Reset tracking parameters for the primary training loop.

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
            self._summary_position = len(self.record_index)

            self._conv_loss = float("inf")
            self._best_conv_loss = float("inf")
            self._best_conv_epoch = 0
            self._best_state: dict[str, Any] | None = None

    @staticmethod
    def _loss_statistics(
        objective: Loss[Kw],
        value: Tensor,
        term_idx: int,
        batch_kwargs: Kw,
    ) -> tuple[float, float]:
        if (
            not isinstance(value, Tensor)
            or value.ndim != 0
            or not torch.isfinite(value).item()
        ):
            raise ValueError("Loss must yield finite scalar tensors")
        total, weight = objective.reporting_statistics(
            value, term_idx, **batch_kwargs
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
        loader: DataLoader[Any, Kw],
        progress_bar: tqdm | None = None,
    ) -> list[float]:
        """
        Train the estimator for a single epoch.
        """

        loss_sums = []
        loss_weights = []
        self.estimator.train()
        self.loss.train()
        for batch_kwargs in loader:
            batch_kwargs = ensure_same_device(batch_kwargs, self.device)
            loss_terms = self.loss(**batch_kwargs)

            for term_idx, (loss_term, optimizer_comp) in enumerate(
                zip(loss_terms, self.optimizer.components, strict=True)
            ):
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

            if progress_bar:
                progress_bar.update(1)
                progress_bar.set_postfix(
                    epoch=self._epoch,
                    mode="opt",
                    data="train",
                    loss=f"{loss_avg:8.2f}",
                )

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
        loader: DataLoader[Any, Kw],
        label: str,
        progress_bar: tqdm | None = None,
    ) -> list[float]:
        """
        Evaluate the estimator over a single epoch.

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

        self.estimator.eval()
        objective.eval()
        if isinstance(self.measure, TorchMeasure):
            self.measure.eval()

        for batch_idx, batch_kwargs in enumerate(loader):
            batch_kwargs = ensure_same_device(batch_kwargs, self.device)
            loss_terms = objective(**batch_kwargs)

            # once-per-session logging
            if self.trace_graph and self._epoch == 0 and batch_idx == 0:
                self._writer.add_graph(
                    ModelWrapper(self.estimator), batch_kwargs
                )
            # once-per-epoch logging
            if batch_idx == 0:
                self.estimator.epoch_write(
                    self._writer, step=self._epoch, group=label, **batch_kwargs
                )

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
                loss_items.append((total / weight, weight))

            if not loss_sums:
                raise ValueError("Loss must yield at least one scalar")

            # set loop loss to running average (reducing if multi-loss)
            loss_avg = sum(
                ls / lw for ls, lw in zip(loss_sums, loss_weights, strict=True)
            ) / len(loss_sums)

            if progress_bar:
                progress_bar.update(1)
                progress_bar.set_postfix(
                    epoch=self._epoch,
                    mode="eval",
                    data=label,
                    loss=f"{loss_avg:8.2f}",
                )

            # log individual loss terms after each batch
            if not loss_items or (
                stage_count is not None and len(loss_items) != stage_count
            ):
                raise ValueError(
                    "Loss must yield a consistent nonzero number of terms"
                )

            stage_count = len(loss_items)
            for term_idx, (loss_item, weight) in enumerate(loss_items):
                self._log_event(
                    label,
                    f"loss_{term_idx}",
                    loss_item,
                    batch=batch_idx,
                    weight=weight,
                )

            # log records for batch
            if self.measure is not None:
                observation = self.measure(**batch_kwargs)
                self.log_record(label, batch_idx, observation)

        if not loss_sums:
            raise ValueError(
                f"Evaluation loader {label!r} is empty; omit absent validation with None"
            )

        avg_losses = [
            ls / lw for ls, lw in zip(loss_sums, loss_weights, strict=True)
        ]

        return avg_losses

    def _eval_loaders(
        self,
        train_loader: DataLoader[Any, Kw],
        val_loader: DataLoader[Any, Kw] | None = None,
        aux_loaders: list[DataLoader[Any, Kw]] | None = None,
        progress_bar: tqdm | None = None,
    ) -> tuple[list[float], list[float] | None, *list[float]]:
        """
        Evaluate estimator over each provided dataloader.

        This method streamlines the general train/val/etc evaluation pipeline
        during training. It triggers logging of summary items, TensorBoard
        writes, etc, and is therefore exclusively intended for use inside the
        primary ``train()`` loop.

        If you find yourself reaching for this method in a public context, you
        should instead work with individual dataloaders and call helper methods
        like ``get_batch_outputs()`` or ``get_batch_metrics()`` while iterating
        over batches. This will have no internal side effects and provides much
        more information (just aggregated losses are provided here).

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

        train_loss = self._eval_epoch(train_loader, "train", progress_bar)

        val_loss = None
        if val_loader is not None:
            val_loss = self._eval_epoch(val_loader, "val", progress_bar)

        aux_loaders = aux_loaders or []
        aux_losses = [
            self._eval_epoch(aux_loader, f"aux{i}", progress_bar)
            for i, aux_loader in enumerate(aux_loaders)
        ]

        return train_loss, val_loss, *aux_losses

    def train(
        self,
        train_loader: DataLoader[Any, Kw],
        val_loader: DataLoader[Any, Kw] | None = None,
        aux_loaders: list[DataLoader[Any, Kw]] | None = None,
        *,
        max_epochs: int = 10,
        stop_after_epochs: int = 5,
        summarize_every: int = 1,
        chkpt_every: int = 1,
        session_name: str | None = None,
        summary_writer: SummaryWriter | None = None,
        restore_best: bool = True,
    ) -> Estimator:
        """
        Run the training pipeline.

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
            dataset: dataset to train the estimator
            batch_estimator_map: function mapping from batch data to expected
                estimator kwargs
            max_epochs: maximum number of training epochs
            stop_after_epochs: number of epochs with stagnant validation losses
                to allow before early stopping.
            chkpt_every: how often model checkpoints should be saved
            session_name: how often model checkpoints should be saved
            summary_writer: TensorBoard writer to use for reporting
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

        logger.info("> Begin train loop:")
        logger.info(f"| > loss: {self.loss}")
        logger.info(f"| > optimizer: {self.optimizer}")
        logger.info(f"| > {max_epochs=}")
        logger.info(f"| > {chkpt_every=}")
        logger.info(f"| > with device: {self.device}")
        logger.info(f"| > core count: {os.cpu_count()}")

        self._session_name = session_name or str(time.time_ns())
        self._summary_position = len(self.record_index)
        tblog_path = Path(self.tblog_dir, self._session_name)
        self._writer = summary_writer or SummaryWriter(str(tblog_path))
        progress_bar = tqdm(train_loader, unit="batch")

        # evaluate model on dataloaders once before training starts
        train_loss, val_loss, *_ = self._eval_loaders(
            train_loader, val_loader, aux_loaders, progress_bar
        )
        conv_loss = val_loss if val_loss is not None else train_loss
        self._conv_loss = sum(conv_loss) / len(conv_loss)
        converged = self._converged(stop_after_epochs)

        while self._epoch < max_epochs and not converged:
            self._epoch += 1
            epoch_start_time = time.time()
            self._train_epoch(train_loader, progress_bar=progress_bar)
            epoch_end_time = time.time() - epoch_start_time
            self._log_event("train", "epoch_duration", epoch_end_time)

            train_loss, val_loss, *_ = self._eval_loaders(
                train_loader, val_loader, aux_loaders, progress_bar
            )
            # determine loss to use for measuring convergence
            conv_loss = val_loss if val_loss is not None else train_loss
            self._conv_loss = sum(conv_loss) / len(conv_loss)
            converged = self._converged(stop_after_epochs)

            if self._epoch % summarize_every == 0:
                self._summarize()
            if self._epoch % chkpt_every == 0:
                self.save_state()

        self._summarize()

        if restore_best:
            if self._best_state is None:
                raise RuntimeError("No finite best state was recorded")
            self._restore_torch_state(self._best_state)

        progress_bar.close()
        if summary_writer is None:
            self._writer.close()

        return self.estimator

    def _converged(
        self, stop_after_epochs: int, *, count_stagnancy: bool = True
    ) -> bool:
        """
        Check if the estimator has converged.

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

        if not math.isfinite(self._conv_loss):
            raise ValueError("Convergence loss must be finite")
        converged = False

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

    def _summarize(self) -> None:
        """
        Flush the training summary to the TensorBoard summary writer and print
        metrics for the current epoch.
        """

        end = len(self.record_index)
        pending = self.record_index[self._summary_position : end]
        groups = pending.scalar_means().get(self._session_name, {})
        if groups:
            print(f"==== Epoch [{self._epoch}] summary ====")
        for group, metrics in groups.items():
            for name, epoch_map in metrics.items():
                for epoch, mean in epoch_map.items():
                    self._writer.add_scalar(f"{group}-{name}", mean, epoch)
                    if epoch == self._epoch:
                        print(f"> [{group}] {name} :: {mean:.2f}")

        self._writer.flush()
        self._summary_position = end

    def log_record(self, group: str, batch: int, observation: O) -> None:
        session, epoch = self._session_name, self._epoch
        record = Record[O](
            session=session,
            group=group,
            epoch=epoch,
            batch=batch,
            observation=observation,
        )
        self.record_index.add(record)

    def _log_event(
        self,
        group: str,
        name: str,
        value: float,
        *,
        batch: int | None = None,
        weight: float = 1.0,
    ) -> None:
        self.record_index.add(
            ScalarRecord(
                session=self._session_name,
                group=group,
                epoch=self._epoch,
                batch=batch,
                observation=value,
                name=name,
                weight=weight,
            )
        )

    def _capture_torch_state(self) -> dict[str, Any]:
        """
        Collect state from PyTorch-specific components.
        """

        return {
            "estimator": self.estimator.state_dict(),
            "loss": self.loss.modules.state_dict(),
            "val_loss": self.val_loss.modules.state_dict(),
            "shared_val_loss": self.val_loss is self.loss,
            "measure": self.measure.modules.state_dict()
            if isinstance(self.measure, TorchMeasure)
            else None,
            "optimizers": [o.state_dict() for o in self.optimizer.components],
        }

    def _restore_torch_state(self, state: dict[str, Any]) -> None:
        """
        Restore state to PyTorch-specific components.
        """

        if state["shared_val_loss"] != (self.val_loss is self.loss):
            raise ValueError(
                "Checkpoint validation-loss sharing differs from Trainer"
            )
        if (state["measure"] is not None) != isinstance(
            self.measure, TorchMeasure
        ):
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

        for optimizer, saved in zip(
            self.optimizer.components, state["optimizers"], strict=True
        ):
            optimizer.load_state_dict(saved)

    def save_state(self) -> None:
        """
        Checkpoint full objective state.
        """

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
        chkpt_path = Path(self.chkpt_dir, self._session_name, chkpt_name)

        chkpt_path.parent.mkdir(parents=True, exist_ok=True)
        chkpt_buffer = BytesIO()
        torch.save(checkpoint, chkpt_buffer)
        chkpt_path.write_bytes(chkpt_buffer.getvalue())

    def load_state(self, chkpt_dir: str, epoch: int) -> None:
        """
        Restore a full checkpoint into already constructed compatible objects.

        Note: reporting history is not captured or restored as part of
        checkpoint management.
        """

        model_class = self.estimator.__class__.__name__
        chkpt_path = Path(chkpt_dir, f"m_{model_class}-e_{epoch}.pth")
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
        self._summary_position = len(self.record_index)
