"""Generic optimizer base.

Development note: when looking at the generic ``Optimizer`` class against the
base ``Loss`` class, only the latter explicitly forms a base for component
objects to be contained within the ``trainlib`` base constructs. For
``Optimizer``, we type this component with a free type variable ``C`` because
we don't have a basic optimizer component class with any core overlapping
structure we want to enforce. Note that we *could* enforce a unified set of
methods, but the general logical flow of optimizers (e.g., across backends like
PyTorch and JAX) is different enough that this really only complicates the API,
not simplify. Further, the backend-specific ``Trainer``s have to be specialized
*around* the optimization flows anyway, so the entire usage pattern for a
backend's optimizer style is made concrete there, in a useful, *applied* way
(rather than needing that, *plus* an entire
``OptimizerComp``/``OptimizerKwargs`` nominal hierarchy, which would have to be
effectively entirely rewritten for each backend). ``LossComp`` shares a much
simpler, functional base and we care about parameterization around its output
type (optimizer components wouldn't have this), so this is a much stronger case
for nominal declaration and backend specialization (which ends up being very
lightweight).
"""

from abc import ABC, abstractmethod
from typing import Self

from trainlib.loss import Loss
from trainlib.estimator import Estimator


class Optimizer[E: Estimator, L: Loss, C](ABC):
    """Optimizer template built around an Estimator structure.

    Method override guide:

    - ``__init__``: handle any parameterization scheme desired. Any optimizer
      components should be stored here but *not constructed*; they must be
      deferred until after an estimator is bound.
    - ``build_components``: construct and return the optimizers using a
      bound ``self.estimator``. Binding calls this once, after device
      placement. Apply ``_prepare_optimizer`` where clipping/hooks are needed.
    - ``.components``: should collect up all optimizer components and return
      them in a tuple. Any such components can be held in whatever
      structures/variables you'd like for any other usage throughout the class
      (e.g., for semantic purposes), but here they need to be explicitly
      wrapped up so downstream logic can consistently access and apply them to
      the same loss targets.
    """

    def __init__(self) -> None:
        """Optimizer constructor.

        Note that there are no optimizer-specific details present in this base
        class constructor (e.g., arguments accepting an optimizer class or
        parameters). This is because the base structure doesn't presuppose any
        particular creation pattern or user supply requirements; a simple
        incarnation, for instance, could fix a concrete optimizer internally
        and tacitly rely on default parameters.

        Note: any optimizer components should be constructed here so that they
        remain persistent throughout the lifetime of the object.
        """
        self._estimator: E | None = None
        self._loss: L | None = None
        self._components: tuple[C, ...] | None = None

    @property
    def estimator(self) -> E:
        """Get bound estimator."""
        if self._estimator is None:
            raise RuntimeError("Bind the optimizer to an estimator first")
        return self._estimator

    @property
    def binding(self) -> tuple[E, L | None] | None:
        """Return the configured estimator and loss if already bound."""
        if self._estimator is None:
            return None
        return self._estimator, self._loss

    @property
    def loss(self) -> L:
        """Get bound loss."""
        if self._loss is None:
            raise RuntimeError("Bind the optimizer to a loss first")
        return self._loss

    @property
    def components(self) -> tuple[C, ...]:
        """Return components in the order of the loss generator's updates."""
        if self._components is None:
            raise RuntimeError("Bind an estimator before accessing components")
        return self._components

    def bind(self, estimator: E, loss: L | None = None) -> Self:
        """Attach an Estimator after placed on its device and build optimizers.

        This method should only be called once (provided optimizer component
        states can have non-trivial side effects when target parameters are
        swapped), and done so after the target parameters (model and loss) have
        been moved to their target device (changing devices after constructing
        optimizer components can cause issues).

        Parameters:
            estimator: model subject to optimization
            loss: optional loss with optimizable hyperparams
        """
        if self._estimator is not None:
            if self._estimator is not estimator or self._loss is not loss:
                raise ValueError(
                    "Optimizer is already bound to a different estimator/loss"
                )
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
        return self

    @abstractmethod
    def build_components(self) -> tuple[C, ...]:
        """Construct persistent optimizer components using the bound model.

        This method should prepare the collection of concrete optimizers
        embodied by the class's optimization strategy. In particular, this
        method should (at least) handle two key things:

        - Create optimizers for each relevant parameter group of the estimator
          and optionally bound loss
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

            optimizer = AdamW(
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
