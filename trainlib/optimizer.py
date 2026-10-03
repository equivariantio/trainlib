from abc import ABC, abstractmethod

from torch import Tensor
from torch.nn.utils import clip_grad_norm_

from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveKwargs
from trainlib.utils.type import OptimizerComp, OptimizerKwargs


class Optimizer[Kw: ObjectiveKwargs](ABC):
    """
    Optimizer template built around an Estimator structure.

    The structure of the ``Optimizer`` class loosely mirrors that of the
    ``Loss`` class. The general intended form here is to accept an estimator
    and a collection of to-be-initialized-optimizer callables, and the
    Optimizer class is then an orchestrator that arranges estimator parameters
    and their connection to the optimizers.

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

    - ``__init__``: handle any parameterized scheme desired (on top of the
      required ``estimator``). Any optimizer components (i.e., concrete torch
      losses of type ``LossComp``) should be *constructed here*.
    - ``.components``: should collect up all optimizer components (which should
      formally be ``torch.optim.Optimizers``) and return them in a tuple. Any
      such components can be held in whatever structures/variables you'd like
      for any other usage throughout the class (e.g., for semantic purposes),
      but here they need to be explicitly wrapped up so downstream logic can
      consistently access and apply them to the same loss targets.
    """

    def __init__(
        self,
        estimator: Estimator[Kw],
        *,
        max_grad_norm: float | None = None,
    ) -> None:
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
            estimator: model subject to optimization.
            max_grad_norm: Max norm value to use for gradient clipping. Note:
                gradient clipping is optimizer-agnostic, hence its presence
        """
        self.estimator = estimator
        self.max_grad_norm = max_grad_norm

    @property
    @abstractmethod
    def components(self) -> tuple[OptimizerComp, ...]:
        """
        Create concrete optimizers.

        This method should prepare the collection of concrete optimizers
        embodied by the class' optimization strategy. In particular, this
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
        optimizer_comp: OptimizerComp,
        optimizer_kwargs: OptimizerKwargs,
    ) -> OptimizerComp:
        """
        Prepare auxiliary optimizer functionality.
        """
        optimizer = optimizer_comp(
            self.estimator.parameters(), **optimizer_kwargs
        )
        optimizer.register_step_pre_hook(self._step_pre_hook)
        optimizer.register_step_post_hook(self._step_post_hook)

        return optimizer

    def _step_pre_hook(
        self,
        optimizer: OptimizerComp,
        *args,
        **kwargs,
    ) -> None:
        del args, kwargs

        if self.max_grad_norm is not None:
            clip_grad_norm_(
                self._get_optimizer_parameters(optimizer),
                max_norm=self.max_grad_norm,
                error_if_nonfinite=True,
            )

    @abstractmethod
    def _step_post_hook(
        self,
        optimizer: OptimizerComp,
        *args,
        **kwargs,
    ) -> None: ...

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
