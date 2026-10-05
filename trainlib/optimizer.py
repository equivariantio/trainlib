from abc import ABC, abstractmethod
from typing import Any, Self, Unpack

from torch import Tensor
import torch
from torch.nn.utils import clip_grad_norm_

from trainlib.loss import Loss
from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveKwargs
from trainlib.utils.type import (
    OptimizerComp,
    OptimizerKwargs,
    OptimizerParameters,
)


class Optimizer[Kw: ObjectiveKwargs](ABC):
    """
    Optimizer template built around an Estimator structure.

    The structure of the ``Optimizer`` class loosely mirrors that of the
    ``Loss`` class. Construction collects optimizer configuration; binding
    supplies the estimator and creates its optimizer components after device
    placement. The wrapper arranges parameter groups and their optimizers.

    The role of components ``LossComp`` and ``OptimizerComp`` are similar in
    the way they parameterize the core logical flow of the objective (for
    ``Loss`` and ``Optimizer``, respectively). They are basically common
    ``torch`` objects, mapping from hyperparameters to concrete operators, and
    their use within ``Loss``/``Optimizer`` is meant to embody an entire
    *class* of usage. For instance, a "supervised" suite accommodates a generic
    supervised learning task setup given it doesn't presuppose a particular
    loss operator, optimization algorithm, etc:

    SupervisedEstimator[Kw]
    SupervisedLoss
    SimpleOptimizer

    Instead, it just conveys that incoming batch data must have attributes that
    can be interpreted as inputs and labels, the inputs will be fed into the
    estimator's forward pass, and that output will be compared with the labels
    in the loss. Such a paradigm is positionally located within a hierarchy of
    such task structures; subclasses may prescribe yet more specific
    interactions, the generic superclasses are even less restrictive.

    Method override guide:

    - ``__init__``: handle any parameterization scheme desired. Any optimizer
      components (i.e., concrete torch losses of type ``LossComp``) should be
      stored here but *not constructed*; they must be deferred until after an
      estimator is bound.
    - ``build_components``: construct and return the torch optimizers using a
      bound ``self.estimator``. Binding calls this once, after device
      placement. Apply ``_prepare_optimizer`` where clipping/hooks are needed.
    - ``.components``: should collect up all optimizer components (which should
      formally be ``torch.optim.Optimizers``) and return them in a tuple. Any
      such components can be held in whatever structures/variables you'd like
      for any other usage throughout the class (e.g., for semantic purposes),
      but here they need to be explicitly wrapped up so downstream logic can
      consistently access and apply them to the same loss targets.
    """

    def __init__(self, *, max_grad_norm: float | None = None) -> None:
        """
        Note that there are no optimizer-specific details present in this base
        class constructor (e.g., arguments accepting an optimizer class or
        parameters). This is because the base structure doesn't presuppose any
        particular creation pattern or user supply requirements; a simple
        incarnation, for instance, could fix a concrete optimizer internally
        and tacitly rely on default parameters.

        Note: any optimizer components should be constructed here so that they
        remain persistent throughout the lifetime of the object.

        Parameters:
            max_grad_norm: Max norm value to use for gradient clipping. Note:
                gradient clipping is optimizer-agnostic, hence its presence
        """
        self._estimator: Estimator[Kw] | None = None
        self._loss: Loss[Kw] | None = None
        self._components: tuple[OptimizerComp, ...] | None = None
        self.max_grad_norm = max_grad_norm
        self._bound_devices: list[tuple[Tensor, torch.device]] = []

    def validate_binding(
        self,
        estimator: Estimator[Kw],
        loss: Loss[Kw] | None = None,
        *,
        device: str | None = None,
    ) -> None:
        """
        Reject conflicting reuse before Trainer relocates any modules.
        """

        if self._estimator is None:
            return

        if self._estimator is not estimator or self._loss is not loss:
            raise ValueError(
                "Optimizer is already bound to a different estimator/loss pair"
            )

        target = torch.device(device) if device is not None else None
        if (
            target is not None
            and target.type == "cuda"
            and target.index is None
        ):
            target = torch.device("cuda", torch.cuda.current_device())

        for parameter, original in self._bound_devices:
            if parameter.device != original or (
                target is not None and original != target
            ):
                raise ValueError(
                    "Cannot relocate a bound optimizer. "
                    "Construct a new optimizer wrapper."
                )

    @property
    def estimator(self) -> Estimator[Kw]:
        if self._estimator is None:
            raise RuntimeError("Bind the optimizer to an estimator first")
        return self._estimator

    @property
    def loss(self) -> Loss[Kw]:
        if self._loss is None:
            raise RuntimeError("Bind the optimizer to a loss first")
        return self._loss

    def bind(
        self, estimator: Estimator[Kw], loss: Loss[Kw] | None = None
    ) -> Self:
        """
        Attach an Estimator after placed on its device and build optimizers.

        This method should only be called once (provided optimizer component
        states can have non-trivial side effects when target parameters are
        swapped), and done so after the target parameters (model and loss) have
        been moved to their target device (changing devices after constructing
        optimizer components can cause issues).

        Parameters:
            estimator: model subject to optimization.
        """
        self.validate_binding(estimator, loss)
        if self._estimator is not None:
            return self

        self._estimator = estimator
        self._loss = loss
        try:
            components = tuple(self.build_components())
            if not components:
                raise ValueError(
                    "Optimizer must provide at least one component"
                )
        except Exception:
            self._estimator = None
            self._loss = None
            raise
        self._components = components
        self._bound_devices = [
            (p, p.device)
            for component in components
            for group in component.param_groups
            for p in group["params"]
        ]

        return self

    @property
    def components(self) -> tuple[OptimizerComp, ...]:
        """Return components in the order of the loss generator's updates."""

        if self._components is None:
            raise RuntimeError("Bind an estimator before accessing components")
        return self._components

    @abstractmethod
    def build_components(self) -> tuple[OptimizerComp, ...]:
        """
        Construct persistent optimizer components using the bound model.

        This method should prepare the collection of concrete optimizers
        embodied by the class's optimization strategy. In particular, this
        method should (at least) handle two key things:

        - Create (PyTorch) optimizers for each relevant parameter group of the
          estimator and optionally bound loss
        - Apply ``_prepare_optimizer`` to set pre/post hooks, etc

        The sequence of optimizers returned can then be expected to be invoked
        *serially* downstream. In ``Trainer.train()``, for instance, optimizer
        steps are taken iteratively, meaning updates to one set of estimator
        parameters (and model outputs produced from those parameters) can
        influence the updates to the set of parameters targeted by a subsequent
        optimizer (for the same data batch/training iteration).

        Note that building component optimizers should happen once, and each
        component capture all relevant parameters at that time of construction
        (from both model and loss, as needed). For instance:

        .. code-block:: python

            optimizer = torch.optim.AdamW(
                [
                    {
                        "params": estimator.parameters(),
                        "lr": model_lr,
                    },
                    {
                        "params": loss.modules.parameters(),
                        "lr": loss_lr,
                        "weight_decay": 0.0,
                    },
                ]
            )
        """
        ...

    def _prepare_optimizer(
        self,
        parameters: OptimizerParameters,
        optimizer_comp: type[OptimizerComp],
        **kwargs: Unpack[OptimizerKwargs],
    ) -> OptimizerComp:
        """
        Prepare optimizer components.

        This method standards component optimizer creation around a selection
        of a bound estimator parameters.

        ``parameters`` may be an iterable of tensors (including Parameters)
        or an iterable of parameter-group dictionaries with ``params`` and
        optional per-group optimizer settings.
        """
        optimizer = optimizer_comp(parameters, **kwargs)
        optimizer.register_step_pre_hook(self._step_pre_hook)
        optimizer.register_step_post_hook(self._step_post_hook)

        return optimizer

    def _step_pre_hook(
        self,
        optimizer: OptimizerComp,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        del args, kwargs

        if self.max_grad_norm is not None:
            clip_grad_norm_(
                self._get_optimizer_parameters(optimizer),
                max_norm=self.max_grad_norm,
                error_if_nonfinite=True,
            )

    def _step_post_hook(
        self,
        optimizer: OptimizerComp,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        del optimizer, args, kwargs

        return None

    @staticmethod
    def _get_optimizer_parameters(
        optimizer: OptimizerComp,
    ) -> list[Tensor]:
        return [
            param
            for param_group in optimizer.param_groups
            for param in param_group["params"]
            if param.grad is not None
        ]
