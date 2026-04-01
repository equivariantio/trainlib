"""
Core interface for training ``Estimators`` with ``Datasets``

.. admonition:: Design of preview ``get_dataloaders()``


    Note how much this method is doing, and the positivity in letting that be
    more explicit elsewhere. The assignment of transforms to datasets before
    wrapping as loaders is chief among these items, alongside the balancing and
    splitting; I think those are hamfisted here to make it work with the old
    setup, but I generally it's not consistent with the name "get dataloaders"
    (i.e., and also balance and split and set transforms)
"""

import os
import time
import logging
from io import BytesIO
from copy import deepcopy
from typing import Any
from pathlib import Path
from collections import defaultdict

import torch
from tqdm import tqdm
from torch import cuda, Tensor
from torch.optim import Optimizer
from torch.nn.utils import clip_grad_norm_
from torch.utils.tensorboard import SummaryWriter

from trainlib.estimator import Estimator, EstimatorKwargs
from trainlib.utils.map import nested_defaultdict
from trainlib.dataloader import EstimatorDataLoader
from trainlib.utils.module import ModelWrapper
from trainlib.utils.session import ensure_same_device

logger: logging.Logger = logging.getLogger(__name__)


class Trainer[I, Kw: EstimatorKwargs]:
    """
    Training interface for optimizing parameters of ``Estimators`` with
    ``Datasets``.

    This class is generic to a dataset item type ``I`` and an estimator kwarg
    type ``Kw``. These are the two primary components ``Trainer`` objects need
    to coordinate: they ultimately rely on a provided map to ensure data items
    (type ``I``) from a dataset are appropriately routed as inputs to key
    estimator methods (like ``forward()`` and ``loss()``), which accept inputs
    of type ``Kw``.
    """

    def __init__(
        self,
        estimator: Estimator[Kw],
        device: str | None = None,
        chkpt_dir: str = "chkpt/",
        tblog_dir: str = "tblog/",
    ) -> None:
        """
        Parameters:
            estimator: ``Estimator`` model object
            device: device on which to carry out training
            chkpt_dir: directory to write model checkpoints
            tblog_dir: directory to write TensorBoard logs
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

        self.estimator = estimator
        self.estimator.to(self.device)
        self._event_log = nested_defaultdict(4, list)

        self.chkpt_dir = Path(chkpt_dir).resolve()
        self.tblog_dir = Path(tblog_dir).resolve()

        self.reset()

    def reset(self, resume: bool = False) -> None:
        """
        Set initial tracking parameters for the primary training loop.

        Parameters:
            resume: if ``True``, just resets the stagnant epoch counter, with
                the aims of continuing any existing training state under
                resumed ``train()`` call. This should likely only be set when
                training is continued on the same dataset and the goal is to
                resume convergence loss-based scoring for a fresh set of
                epochs. If even that element of the training loop should resume
                (which should only happen if a training loop was interrupted or
                a max epoch limit was reached), then this method shouldn't be
                called at all between ``train()`` invocations.
        """

        self._stagnant_epochs = 0

        if not resume:
            self._epoch: int = 0
            self._summary = defaultdict(lambda: defaultdict(list))

            self._conv_loss = float("inf")
            self._best_conv_loss = float("inf")
            self._best_conv_epoch = 0
            self._best_model_state_dict: dict[str, Any] = {}

    def _train_epoch(
        self,
        loader: EstimatorDataLoader[Any, Kw],
        optimizers: tuple[Optimizer, ...],
        max_grad_norm: float | None = None,
        progress_bar: tqdm | None = None,
    ) -> list[float]:
        """
        Train the estimator for a single epoch.
        """

        loss_sums = []
        self.estimator.train()
        for i, batch_kwargs in enumerate(loader):
            batch_kwargs = ensure_same_device(batch_kwargs, self.device)
            losses = self.estimator.loss(**batch_kwargs)

            for o_idx, (loss, optimizer) in enumerate(
                zip(losses, optimizers, strict=True)
            ):
                if len(loss_sums) <= o_idx:
                    loss_sums.append(0.0)
                loss_sums[o_idx] += loss.item()

                optimizer.zero_grad()
                loss.backward()

                # clip gradients for optimizer's parameters
                if max_grad_norm is not None:
                    clip_grad_norm_(
                        self._get_optimizer_parameters(optimizer),
                        max_norm=max_grad_norm
                    )

                optimizer.step()

            # set loop loss to running average (reducing if multi-loss)
            loss_avg = sum(loss_sums) / (len(loss_sums)*(i+1))

            if progress_bar:
                progress_bar.update(1)
                progress_bar.set_postfix(
                    epoch=self._epoch,
                    mode="opt",
                    data="train",
                    loss=f"{loss_avg:8.2f}",
                )

        # step estimator hyperparam schedules
        self.estimator.epoch_step()

        return loss_sums

    def _eval_epoch(
        self,
        loader: EstimatorDataLoader[Any, Kw],
        label: str,
        progress_bar: tqdm | None = None,
    ) -> list[float]:
        """
        Perform and record validation scores for a single epoch.

        .. On summary writers::

            See the similarly titled note for ``_train_epoch()`` for general
            remarks about optimizers and how we're recording losses/metrics.
            The same mostly applies here in the validation setting, but we
            crucially aren't stepping forward ``_step`` between batches. This
            means that, even though we're writing losses and metrics once for
            each val batch, those values are simply piling up under the same
            summary item name. This is consistent with how we report training
            items: the model isn't changing across val batches, so these don't
            get plotted at different step points (which might be interpreted as
            performance along model progression when it's actually variation
            across batches). Currently, this "piling" means we actually write
            batch values to the same event name at the same step rather than
            manually averaging beforehand; we defer the handling to TB, and
            although that may technically be discouraged, the val plots render
            collections effectively as a vertical line between the min and max
            value (which I find to be a satisfactory way to view cross-batch
            variation during each val epoch).
        """

        loss_sums = []
        self.estimator.eval()
        for i, batch_kwargs in enumerate(loader):
            batch_kwargs = ensure_same_device(batch_kwargs, self.device)
            losses = self.estimator.loss(**batch_kwargs)

            # once-per-session logging
            if self._epoch == 0 and i == 0:
                self._writer.add_graph(
                    ModelWrapper(self.estimator), batch_kwargs
                )
            # once-per-epoch logging
            if i == 0:
                self.estimator.epoch_write(
                    self._writer,
                    step=self._epoch,
                    group=label,
                    **batch_kwargs
                )

            loss_items = []
            for o_idx, loss in enumerate(losses):
                if len(loss_sums) <= o_idx:
                    loss_sums.append(0.0)

                loss_item = loss.item()
                loss_sums[o_idx] += loss_item
                loss_items.append(loss_item)

            # set loop loss to running average (reducing if multi-loss)
            loss_avg = sum(loss_sums) / (len(loss_sums)*(i+1))

            if progress_bar:
                progress_bar.update(1)
                progress_bar.set_postfix(
                    epoch=self._epoch,
                    mode="eval",
                    data=label,
                    loss=f"{loss_avg:8.2f}",
                )

            # log individual loss terms after each batch
            for o_idx, loss_item in enumerate(loss_items):
                self._log_event(label, f"loss_{o_idx}", loss_item)

            # log metrics for batch
            estimator_metrics = self.estimator.metrics(**batch_kwargs)
            for metric_name, metric_value in estimator_metrics.items():
                self._log_event(label, metric_name, metric_value)

        avg_losses = [loss_sum / (i+1) for loss_sum in loss_sums]

        return avg_losses

    def _eval_loaders(
        self,
        train_loader: EstimatorDataLoader[Any, Kw],
        val_loader: EstimatorDataLoader[Any, Kw] | None = None,
        aux_loaders: list[EstimatorDataLoader[Any, Kw]] | None = None,
        progress_bar: tqdm | None = None,
    ) -> tuple[list[float], list[float] | None, *list[float]]:
        """
        Evaluate estimator over each provided dataloader.

        This streamlines the general train/val/etc evaluation pipeline during
        training. This triggers logging of summary items, TensorBoard writes,
        etc, and is therefore exclusively intended for use inside the primary
        ``train()`` loop.

        If looking to use this method publicly, you should instead work with
        individual dataloaders and call helper methods like
        ``get_batch_outputs()`` or ``get_batch_metrics()`` while iterating over
        batches. This will have no internal side effects and provides much more
        information (just aggregated losses are provided here).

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
        train_loader: EstimatorDataLoader[Any, Kw],
        val_loader: EstimatorDataLoader[Any, Kw] | None = None,
        aux_loaders: list[EstimatorDataLoader[Any, Kw]] | None = None,
        *,
        lr: float = 1e-3,
        eps: float = 1e-8,
        max_grad_norm: float | None = None,
        max_epochs: int = 10,
        stop_after_epochs: int = 5,
        summarize_every: int = 1,
        chkpt_every: int = 1,
        session_name: str | None = None,
        summary_writer: SummaryWriter | None = None,
    ) -> Estimator:
        """
        .. todo::

            - consider making the dataloader ``collate_fn`` an explicit
              parameter with a type signature that reflects ``B``, connecting
              the ``batch_estimator_map`` somewhere. Might also re-type a
              ``DataLoader`` in-house to allow a generic around ``B``
            - Rework the validation specification. Accept something like a
              "validate_with" parameter, or perhaps just move entirely to
              accepting a dataloader list, label list. You might then also need
              a "train_with," and you could set up sensible defaults so you
              basically have the same interaction as now. The "problem" is you
              always need a train set, and there's some clearly dependent logic
              on a val set, but you don't *need* val, so this should be
              slightly reworked (and the more general, *probably* the better in
              this case, given I want to plug into the Plotter with possibly
              several purely eval sets over the model training lifetime).

        Note: this method attempts to implement a general scheme for passing
        needed items to the estimator's loss function from the dataloader. The
        abstract ``Estimator`` base only requires the model output be provided
        for any given loss calculation, but concrete estimators will often
        require additional arguments (e.g., labels or length masks, as is the
        case with sequential models). In any case, this method defers any
        further logic to the ``loss`` method of the underlying estimator, so
        one should take care to synchronize the sample structure with `dataset`
        to match that expected by ``self.estimator.loss(...)``.

        .. admonition:: On ``batch_estimator_map``

            Dataloader collate functions are responsible for mapping a
            collection of items into an item of collections, roughly speaking.
            If items are tuples of tensors,

            .. code-block:: text

                [
                    ( [1, 1], [1, 1] ),
                    ( [2, 2], [2, 2] ),
                    ( [3, 3], [3, 3] ),
                ]

            the collate function maps back into the item skeleton, producing a
            single tuple of (stacked) tensors

            .. code-block:: text

                ( [[1, 1],
                   [2, 2],
                   [3, 3]],

                  [[1, 1],
                   [2, 2],
                   [3, 3]] )

            This function should map from batches - which *may* be item
            shaped, i.e., have an ``I`` skeleton, even if stacked items may be
            different on the inside - into estimator keyword arguments (type
            ``Kw``). Collation behavior from a DataLoader (which can be
            customized) doesn't consistently yield a known type shape, however,
            so it's not appropriate to use ``I`` as the callable param type.

        .. admonition:: On session management

            This method works around an implicit notion of training sessions.
            Estimators are set during instantiation and effectively coupled
            with ``Trainer`` instances, but datasets can be supplied
            dynamically here. One can, for instance, run under one condition
            (specific dataset, number of epochs, etc), then resume later under
            another. Relevant details persist across calls: the estimator is
            still attached, best val scores stowed, current epoch tracked. By
            default, new ``session_names`` are always generated, but you can
            write to the same TB location if you using the same
            ``session_name`` across calls; that's about as close to a direct
            training resume as you could want.

            If restarting training on new datasets, including short
            fine-tuning on training-plus-validation data, it's often sensible
            to call ``.reset()`` between ``.train()`` calls. While the same
            estimator will be used, tracked variables will be wiped; subsequent
            model updates take place under a fresh epoch, no val losses, and be
            logged under a separate TB session. This is the general approach to
            "piecemeal" training, i.e., incremental model updates under varying
            conditions (often just data changes).

        .. warning::

            Validation convergence when there are multiple losses may be
            ambiguous. These are cases where certain parameter sets are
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
            lr: learning rate (default: 1e-3)
            eps: adam EPS (default: 1e-8)
            max_grad_norm: upper bound to use when clipping gradients. If left
                as ``None``, no gradient clipping is performed.
            max_epochs: maximum number of training epochs
            stop_after_epochs: number of epochs with stagnant validation losses
                to allow before early stopping. If training stops earlier, the
                parameters for the best recorded validation score are loaded
                into the estimator before the method returns. If
                `stop_after_epochs >= max_epochs`, the estimator will train
                over all epochs and return as is, irrespective of validation
                scores.
            batch_size: size of batch to use when training on the provided
                dataset
            val_split_frac: fraction of dataset to use for validation
            chkpt_every: how often model checkpoints should be saved
        """

        logger.info("> Begin train loop:")
        logger.info(f"| > {lr=}")
        logger.info(f"| > {eps=}")
        logger.info(f"| > {max_epochs=}")
        logger.info(f"| > {chkpt_every=}")
        logger.info(f"| > with device: {self.device}")
        logger.info(f"| > core count: {os.cpu_count()}")

        self._session_name = session_name or str(int(time.time()))
        tblog_path = Path(self.tblog_dir, self._session_name)
        self._writer = summary_writer or SummaryWriter(f"{tblog_path}")
        progress_bar = tqdm(train_loader, unit="batch")

        # evaluate model on dataloaders once before training starts
        train_loss, val_loss, *_ = self._eval_loaders(
            train_loader, val_loader, aux_loaders, progress_bar
        )
        conv_loss = val_loss if val_loss else train_loss
        self._conv_loss = sum(conv_loss) / len(conv_loss)

        optimizers = self.estimator.optimizers(lr=lr, eps=eps)

        while self._epoch < max_epochs and not self._converged(stop_after_epochs):
            self._epoch += 1
            #train_frac = f"{self._epoch}/{max_epochs}"
            #stag_frac = f"{self._stagnant_epochs}/{stop_after_epochs}"
            #print(f"Training epoch {train_frac}...")
            #print(f"Stagnant epochs {stag_frac}...")

            epoch_start_time = time.time()
            self._train_epoch(
                train_loader,
                optimizers,
                max_grad_norm,
                progress_bar=progress_bar
            )
            epoch_end_time = time.time() - epoch_start_time
            self._log_event("train", "epoch_duration", epoch_end_time)

            train_loss, val_loss, *_ = self._eval_loaders(
                train_loader, val_loader, aux_loaders, progress_bar
            )
            # determine loss to use for measuring convergence
            conv_loss = val_loss if val_loss else train_loss
            self._conv_loss = sum(conv_loss) / len(conv_loss)

            if self._epoch % summarize_every == 0:
                self._summarize()
            if self._epoch % chkpt_every == 0:
                self.save_model()

        return self.estimator

    def _converged(self, stop_after_epochs: int) -> bool:
        """
        Check if model has converged.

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

        if self._conv_loss < self._best_conv_loss:
            self._stagnant_epochs = 0
            self._best_conv_loss = self._conv_loss
            self._best_conv_epoch = self._epoch
            self._best_model_state_dict = deepcopy(self.estimator.state_dict())
        else:
            self._stagnant_epochs += 1

        if self._stagnant_epochs >= stop_after_epochs:
            self.estimator.load_state_dict(self._best_model_state_dict)
            converged = True

        return converged

    def _summarize(self) -> None:
        """
        Flush the training summary to the TensorBoard summary writer and print
        metrics for the current epoch.
        """

        print(f"==== Epoch [{self._epoch}] summary ====")
        for (group, name), epoch_map in self._summary.items():
            for epoch, values in epoch_map.items():
                # compute average over batch items recorded for the epoch
                mean = torch.tensor(values).mean().item()
                self._writer.add_scalar(f"{group}-{name}", mean, epoch)
                if epoch == self._epoch:
                    print(
                        f"> ({len(values)}) [{group}] {name} :: {mean:.2f}"
                    )

        self._writer.flush()
        self._summary = defaultdict(lambda: defaultdict(list))

    def _get_optimizer_parameters(
        self,
        optimizer: torch.optim.Optimizer,
    ) -> list[Tensor]:
        return [
            param
            for param_group in optimizer.param_groups
            for param in param_group["params"]
            if param.grad is not None
        ]

    def _log_event(self, group: str, name: str, value: float) -> None:
        session, epoch = self._session_name, self._epoch

        self._summary[group, name][epoch].append(value)
        self._event_log[session][group][name][epoch].append(value)

    def save_model(self) -> None:
        """
        Save a model checkpoint.
        """

        model_buff = BytesIO()
        torch.save(self.estimator.state_dict(), model_buff)
        model_buff.seek(0)

        model_class = self.estimator.__class__.__name__
        chkpt_name = f"m_{model_class}-e_{self._epoch}.pth"

        chkpt_dir = Path(self.chkpt_dir, self._session_name)
        chkpt_path = Path(chkpt_dir, chkpt_name)

        chkpt_dir.mkdir(parents=True, exist_ok=True)
        chkpt_path.write_bytes(model_buff.getvalue())

    def load_model(self, chkpt_dir: str, epoch: int) -> None:
        """
        Load a model checkpoint from a given epoch.

        Note that this assumes the model was saved via
        ``Trainer.save_model()``, and the estimator provided to this
        ``Trainer`` instance matches the architecture of the checkpoint model
        being loaded.

        Parameters:
            epoch: epoch of saved model
            chkpt_dir: 
        """

        model_class = self.estimator.__class__.__name__
        chkpt_name = f"m_{model_class}-e_{epoch}.pth"
        chkpt_path = Path(chkpt_dir, chkpt_name)

        model_buff = BytesIO(chkpt_path.read_bytes())
        model_buff.seek(0)

        model_dict = torch.load(model_buff, weights_only=True)
        self.estimator.load_state_dict(model_dict)
