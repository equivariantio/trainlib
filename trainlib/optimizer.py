from abc import ABC, abstractmethod
from typing import Any, Self, Unpack

from torch import Tensor
from torch.nn.utils import clip_grad_norm_

from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveKwargs
from trainlib.utils.type import OptimizerComp, OptimizerKwargs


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
        self._components: tuple[OptimizerComp, ...] | None = None
        self.max_grad_norm = max_grad_norm

    @property
    def estimator(self) -> Estimator[Kw]:
        if self._estimator is None:
            raise RuntimeError("Bind the optimizer to an estimator first")
        return self._estimator

    def bind(self, estimator: Estimator[Kw]) -> Self:
        """
        Build once for a model already placed on its final device.

        Binding again to the same model preserves optimizer state and hooks.
        A different model requires a new wrapper. Do not relocate the model
        after binding.

        Parameters:
            estimator: model subject to optimization.
        """
        if self._estimator is not None:
            if self._estimator is not estimator:
                raise ValueError(
                    "Optimizer is already bound to a different estimator"
                )
            return self
        self._estimator = estimator
        try:
            components = tuple(self.build_components())
            if not components:
                raise ValueError(
                    "An optimizer must provide at least one component"
                )
        except Exception:
            self._estimator = None
            raise
        self._components = components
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

        - Create Torch optimizers for each parameter group of the estimator
        - Apply ``_prepare_optimizer`` to set pre/post hooks, etc

        The sequence of optimizers returned can then be expected to be invoked
        *serially* downstream. In ``Trainer.train()``, for instance, optimizer
        steps are taken iteratively, meaning updates to one set of estimator
        parameters (and model outputs produced from those parameters) can
        influence the updates to the set of parameters targeted by a subsequent
        optimizer (for the same data batch/training iteration).

        """
        ...

    def _prepare_optimizer(
        self,
        parameters: Parameters,
        optimizer_comp: type[OptimizerComp],
        **kwargs: Unpack[OptimizerKwargs],
    ) -> OptimizerComp:
        """
        Prepare auxiliary optimizer functionality.

        Facilitates flexible component optimizer creation around a selection of
        a bound estimator parameters.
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
