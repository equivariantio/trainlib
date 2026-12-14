"""Core interface for training ``Estimators``."""

from __future__ import annotations

import os
import math
import time
import logging
from abc import ABC, abstractmethod
from types import MappingProxyType
from typing import Any, cast
from pathlib import Path
from contextlib import AbstractContextManager
from collections.abc import Mapping

import numpy as np

from trainlib.loss import Loss, Apply, LossStage
from trainlib.record import RecordIndex
from trainlib.channel import Channel
from trainlib.measure import Measure
from trainlib.channels import (
    LossChannel,
    DurationChannel,
)
from trainlib.reporter import Reporter, ReportingSession
from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveData
from trainlib.optimizer import Optimizer
from trainlib.dataloader import DataLoader

logger: logging.Logger = logging.getLogger(__name__)


class Trainer[D: ObjectiveData, E: Estimator, I, O, V, C](ABC):
    """Training interface for optimizing parameters of ``Estimators``.

    The ``Trainer`` primarily servers as a *generic orchestrator of
    objectives*. Compatible objective-wise constructs like ``Estimator``,
    ``Loss``, ``Optimizer``, ``DataLoader``, ``Plotter``, ``Reporter``, etc,
    all coalesce here, collectively representing a highly configurable class of
    model training and reporting pipelines.

    This class is generic to a dataset item type ``I``, an objective kwarg
    type ``D``, estimator type ``E``, value type ``V``, observation type ``O``,
    and optimizer component type ``C``.

    The data types (``I`` and ``D``) are the primary components ``Trainer``
    objects need to coordinate: they ultimately rely on a provided map to
    ensure data items (type ``I``) from a dataset are appropriately routed as
    inputs to key estimator methods (namely ``forward()``) and ``Loss``
    operators, which should generally be coordinated around the same object
    type and accept arguments of shape ``D``.
    """

    checkpoint_suffix = ".ckpt"

    def __init__(
        self,
        estimator: E,
        optimizer: Optimizer[E, Loss[D, E, V], C],
        loss: Loss[D, E, V],
        val_loss: Loss[D, E, V] | None = None,
        reporter: Reporter[D, O] | None = None,
        device: str = "cpu",
        chkpt_dir: str | Path = "chkpt/",
        *,
        measures: Mapping[type[Channel[O, Any]], Measure[D, E, O, []]]
        | None = None,
    ) -> None:
        """Initialize Trainer instance.

        Parameters:
            estimator: ``Estimator`` model object
            optimizer: policy supplying backend-specific optimizer components
            loss: objective for training
            val_loss: optional objective for evaluation and model selection
            measures: auxiliary observations keyed by their recording channel.
                Each channel identifies one measure; omitted means no measures.
            reporter: live reporting policy. Defaults to console and progress
                reporting
            device: device on which to carry out training (defaults to CPU)
            chkpt_dir: directory to write model checkpoints
        """
        self._measures = MappingProxyType(dict(measures or {}))
        self.record_index = RecordIndex(
            channels=(LossChannel, DurationChannel)
        )
        for channel in self.measures:
            if channel.name in (LossChannel.name, DurationChannel.name):
                raise ValueError("Auxiliary measures need their own channels")
            self.record_index.register(channel)

        self.device = device
        self.estimator = estimator
        self.optimizer = optimizer
        self.loss = loss
        self.val_loss = loss if val_loss is None else val_loss

        self._batch_flow = type(self)._execute_flow
        self._check_optimizer_binding()
        self._prepare()

        self.chkpt_dir = Path(chkpt_dir).resolve()
        self.reporter = Reporter() if reporter is None else reporter

        self.reset()

    @property
    def measures(self) -> Mapping[type[Channel[O, Any]], Measure[D, E, O, []]]:
        """Get auxiliary measures."""
        return self._measures

    def _check_optimizer_binding(self) -> None:
        """Check the ``Trainer``'s optimizer is consistent with the instance.

        This method verifies the provided optimizer is bound to the instance's
        estimator and loss before the preparation step (which will be expected
        to invoke ``self.optimizer.bind(...)``). Note that ``Optimizer.bind``
        already checks for internal consistency (it won't accept a new
        model/loss if one's already bound), but this method checks that
        model/loss, *if already bound*, is the same as that given to the
        ``Trainer``.
        """
        binding = self.optimizer.binding
        if binding is None:
            return

        estimator, loss = binding
        if estimator is not self.estimator or loss is not self.loss:
            raise ValueError(
                "Optimizer is already bound to a different estimator/loss"
            )

    @abstractmethod
    def _prepare(self) -> None:
        """Prepare component placement, then bind the optimizer.

        The Trainer has already checked the optimizer's binding identity.
        Backends handle placement checks and hardware reporting.
        """
        ...

    @abstractmethod
    def _prepare_batch(self, data: D) -> D:
        """Prepare a batch for the backend's execution device or placement."""
        ...

    @abstractmethod
    def _execution_context(
        self, *, training: bool
    ) -> AbstractContextManager[None]:
        """Set component modes and scope gradient recording for an epoch.

        Evaluation includes both the objective and auxiliary measures.
        """
        ...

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
            self._model_epoch: int = 0

            self._conv_loss = float("inf")
            self._best_conv_loss = float("inf")
            self._best_conv_epoch = 0
            self._best_state: dict[str, Any] | None = None

    @abstractmethod
    def _validate_loss_value(self, value: V) -> None: ...

    def _loss_statistics(
        self,
        objective: Loss[D, E, V],
        value: V,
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
        self._validate_loss_value(value)

        total, weight = objective.reporting_statistics(
            batch_kwargs, value, term_idx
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

    @staticmethod
    @abstractmethod
    def _train_batch[**P, *Q](
        batch_data: D,
        estimator: E,
        components: tuple[C, ...],
        loss_stage: LossStage[D, E, V, P, *Q],
        stage_index: int,
        /,
        *aux_args: P.args,
        **aux_kwargs: P.kwargs,
    ) -> tuple[V, *Q]: ...

    @staticmethod
    @abstractmethod
    def _eval_batch[**P, *Q](
        batch_data: D,
        estimator: E,
        components: tuple[C, ...],
        loss_stage: LossStage[D, E, V, P, *Q],
        stage_index: int,
        /,
        *aux_args: P.args,
        **aux_kwargs: P.kwargs,
    ) -> tuple[V, *Q]: ...

    @classmethod
    def _execute_flow(
        cls,
        batch_data: D,
        estimator: E,
        objective: Loss[D, E, V],
        components: tuple[C, ...],
        *,
        train: bool,
    ) -> tuple[V, ...]:
        values: list[V] = []
        execute = cls._train_batch if train else cls._eval_batch

        def apply[**P, *Q](
            loss_stage: LossStage[D, E, V, P, *Q],
            /,
            *aux_args: P.args,
            **aux_kwargs: P.kwargs,
        ) -> tuple[V, *Q]:
            # number of recorded loss outputs tell us which stage we're at
            stage_index = len(values)
            result = execute(
                batch_data,
                estimator,
                components,
                loss_stage,
                stage_index,
                *aux_args,
                **aux_kwargs,
            )
            values.append(result[0])
            return result

        # explicit cast here to assert the apply() meets the type contract
        # expressed by Apply - ty currently fails to recognize this implicitly
        objective.flow(cast(Apply[D, E, V], apply))

        return tuple(values)

    def _summarize_losses(
        self, objective: Loss[D, E, V], values: tuple[V, ...], batch_data: D
    ) -> tuple[list[float], list[float]]:
        loss_totals = []
        loss_weights = []

        for stage_index, value in enumerate(values):
            total, weight = self._loss_statistics(
                objective, value, stage_index, batch_data
            )
            loss_totals.append(total)
            loss_weights.append(weight)

        return loss_totals, loss_weights

    def _run_batch(
        self, objective: Loss[D, E, V], batch_data: D, train: bool
    ) -> tuple[list[float], list[float]]:
        values = self._batch_flow(
            batch_data,
            self.estimator,
            objective,
            self.optimizer.components,
            train=train,
        )
        return self._summarize_losses(objective, values, batch_data)

    def _train_epoch(
        self,
        loader: DataLoader[Any, D],
        reporting: ReportingSession[D, O] | None = None,
    ) -> tuple[float, ...]:
        """Train the estimator for a single epoch."""
        sum_loss_totals = None
        sum_loss_weights = None

        if reporting is not None:
            reporting.start_phase("opt", "train", self._epoch)

        with self._execution_context(training=True):
            for batch_data in loader:
                batch_data = self._prepare_batch(batch_data)
                loss_totals, loss_weights = self._run_batch(
                    self.loss, batch_data, train=True
                )

                if not loss_totals:
                    raise ValueError("Loss must yield at least one scalar")

                loss_totals = np.array(loss_totals)
                loss_weights = np.array(loss_weights)

                if sum_loss_totals is None:
                    sum_loss_totals = np.zeros_like(loss_totals)
                if sum_loss_weights is None:
                    sum_loss_weights = np.zeros_like(loss_weights)

                sum_loss_totals += loss_totals
                sum_loss_weights += loss_weights

                # compute running average loss using aggregated sums and
                # weights (further averaging over loss terms if multi-loss)
                loss_avg = np.mean(sum_loss_totals / sum_loss_weights)

                if reporting is not None:
                    reporting.advance(loss_avg)

        if sum_loss_totals is None:
            raise ValueError(
                "Training loader must contain batches and loss terms"
            )

        # compute final normalized loss terms
        avg_losses = sum_loss_totals / sum_loss_weights
        return tuple(map(float, avg_losses))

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
        sum_loss_totals = None
        sum_loss_weights = None

        stage_count = None
        objective = self.loss if label == "train" else self.val_loss
        epoch = self._model_epoch if epoch is None else epoch

        if reporting is not None:
            reporting.start_phase("eval", label, epoch)

        with self._execution_context(training=False):
            for batch_idx, batch_data in enumerate(loader):
                batch_data = self._prepare_batch(batch_data)
                if batch_idx == 0 and reporting is not None:
                    reporting.observe_batch(batch_data, self.estimator)
                loss_totals, loss_weights = self._run_batch(
                    objective, batch_data, train=False
                )

                if not loss_totals:
                    raise ValueError("Loss must yield at least one scalar")

                loss_items = list(zip(loss_totals, loss_weights, strict=True))
                loss_totals = np.array(loss_totals)
                loss_weights = np.array(loss_weights)

                if sum_loss_totals is None:
                    sum_loss_totals = np.zeros_like(loss_totals)
                if sum_loss_weights is None:
                    sum_loss_weights = np.zeros_like(loss_weights)

                sum_loss_totals += loss_totals
                sum_loss_weights += loss_weights

                # compute running average loss using aggregated sums and
                # weights (further averaging over loss terms if multi-loss)
                loss_avg = np.mean(sum_loss_totals / sum_loss_weights)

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

                # log each auxiliary observation on its own channel
                for channel, measure in self.measures.items():
                    observation = measure(batch_data, self.estimator)
                    self.log_record(
                        channel,
                        observation,
                        group=label,
                        batch=batch_idx,
                        session=session,
                        epoch=epoch,
                    )

        if sum_loss_totals is None:
            raise ValueError(f"Evaluation loader {label!r} is empty")

        # compute final normalized loss terms
        avg_losses = sum_loss_totals / sum_loss_weights
        return tuple(map(float, avg_losses))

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
        restore_best: bool = True,
    ) -> E:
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
            write to the same reporting session if you provide the same
            ``session_name`` across calls; that's about as close to a direct
            training resume as you could want.

            If restarting training on new datasets, including short
            fine-tuning on training-plus-validation data, it's often sensible
            to call ``.reset()`` between ``.train()`` calls. While the same
            estimator will be used, tracked variables will be wiped; subsequent
            model updates take place under a fresh epoch, no val losses, and
            can be logged under a separate reporting session. This is the
            general approach to "piecemeal" training, i.e., incremental model
            updates under varying conditions (often just data changes).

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
            self.estimator.set_epoch(self._model_epoch)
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
                self._model_epoch = self._epoch
                self.estimator.set_epoch(self._model_epoch)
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
                self._restore_state(self._best_state)
                self._model_epoch = self._best_conv_epoch
                self.estimator.set_epoch(self._model_epoch)

        if final_loaders:
            selected_epoch = self._model_epoch

            with self.reporter.session(
                "final",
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
            self._best_conv_epoch = self._model_epoch
            self._best_state = self._capture_state()

        elif count_stagnancy:
            self._stagnant_epochs += 1

        if self._stagnant_epochs >= stop_after_epochs:
            converged = True

        return converged

    def log_record[R](
        self,
        channel: type[Channel[R, Any]],
        value: R,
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

    @abstractmethod
    def _capture_state(self) -> dict[str, Any]:
        """Snapshot backend state.

        This method should be overridden by a backend-specific ``Trainer``
        subclass, and will likely need to include estimator, objective,
        measure, and optimizer state required for reproducing or continuing the
        current training session.
        """
        ...

    @abstractmethod
    def _restore_state(self, state: dict[str, Any]) -> None:
        """Restore backend state into the ``Trainer`` components.

        Like ``_capture_state()``, this method should be overridden by
        backend-specific ``Trainer`` classes, and should restore the state
        captured by that method.
        """
        ...

    @abstractmethod
    def _write_checkpoint(
        self, path: Path, checkpoint: dict[str, Any]
    ) -> None:
        """Serialize and write a checkpoint."""
        ...

    @abstractmethod
    def _read_checkpoint(self, path: Path) -> dict[str, Any]:
        """Read and deserialize a checkpoint at the provided path."""
        ...

    def save_state(self, path: str | Path | None = None) -> Path:
        """Checkpoint objective state and return the saved path."""
        checkpoint = {
            "schema": 1,
            "state": self._capture_state(),
            "epoch": self._epoch,
            "model_epoch": self._model_epoch,
            "conv_loss": self._conv_loss,
            "best_conv_loss": self._best_conv_loss,
            "best_conv_epoch": self._best_conv_epoch,
            "stagnant_epochs": self._stagnant_epochs,
            "best_state": self._best_state,
        }
        model_class = self.estimator.__class__.__name__
        chkpt_name = f"m_{model_class}-e_{self._epoch}{self.checkpoint_suffix}"
        chkpt_path = (
            Path(path)
            if path is not None
            else Path(self.chkpt_dir, self._session_name, chkpt_name)
        )

        chkpt_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_checkpoint(chkpt_path, checkpoint)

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
            else Path(
                chkpt_dir, f"m_{model_class}-e_{epoch}{self.checkpoint_suffix}"
            )
        )
        saved = self._read_checkpoint(chkpt_path)

        if saved.get("schema") != 1:
            raise ValueError(
                "Expected a full Trainer checkpoint with schema 1"
            )

        self._restore_state(saved["state"])
        self._epoch = saved["epoch"]
        self._model_epoch = saved.get("model_epoch", self._epoch)
        self.estimator.set_epoch(self._model_epoch)
        self._conv_loss = saved["conv_loss"]
        self._best_conv_loss = saved["best_conv_loss"]
        self._best_conv_epoch = saved["best_conv_epoch"]
        self._stagnant_epochs = saved["stagnant_epochs"]
        self._best_state = saved["best_state"]
