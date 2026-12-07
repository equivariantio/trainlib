"""Constructs for loss strategies.

Concrete loss components extend ``LossComp`` and can be registered by their
backend for use in configurations.
"""

from abc import ABC, abstractmethod
from typing import Unpack, Literal, Protocol, TypedDict, Concatenate
from collections.abc import Callable

from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveData

type LossStage[D: ObjectiveData, E: Estimator, V, **P, *Q] = Callable[
    Concatenate[D, E, P], tuple[V, *Q]
]


class Apply[D: ObjectiveData, E: Estimator, V](Protocol):
    """Callable loss stage application base.

    ``Apply`` is generally used as an "optimization-aware shell" that allows a
    training loop (like that implemented by the ``Trainer``) to provide
    functional behavior that needs to take place *around* a loss stage's
    evaluation. This gives us a natural way to express sophisticated, chained
    loss strategies consisting of several stages while permitting appropriate
    training updates *in-between those stages* (e.g., 2-stage adversarial
    training, where we need a parameter update to be applied to a model after
    the 1st loss stage but before evaluating the 2nd loss stage).
    """

    def __call__[**P, *Q](
        self,
        loss_stage: LossStage[D, E, V, P, *Q],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> tuple[V, *Q]:
        """Apply a provided loss stage."""
        ...


class LossKwargs(TypedDict, total=False):
    """Nominal loss component attributes class."""

    reduction: Literal["none", "mean", "sum"]


class LossComp[**P, V](ABC):
    """Nominal base for backend loss components."""

    @abstractmethod
    def __init__(self, **kwargs: Unpack[LossKwargs]) -> None:
        """Construct loss component from bound kwargs."""
        ...

    @abstractmethod
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> V:
        """Evaluate the loss component to produce value of type ``V``."""
        ...


class Loss[D: ObjectiveData, E: Estimator, V](ABC):
    """Base nominal loss class.

    Loss classes work from the exposed computational API of a given Estimator.
    They embody the skeleton of a loss "flow," with precise operations
    remaining specifiable by the user depending on task. In this sense,
    ``Loss`` definitions are parametrizable up to their operational internals;
    it is more of the structure that *supports* a class of losses rather than a
    concrete loss itself.

    Override ``flow`` to call ``apply`` once for each optimization stage.
    Each stage can be a function, bound method, or callable object.
    The trainer completes that stage's update before returning its value and
    auxiliaries to the flow.

    .. Development note on decoupling losses from ``Estimators``:

       Estimators could define and include their own loss flow within the
       class, and indeed allow specifying various loss operators through method
       arguments. However, decoupling in this manner allows Estimators to
       leverage not just various losses but various *loss flows*, where a loss
       flow is something like a particular functional shape with holes for
       concrete loss operators. Providing that level of flexibility within the
       Estimator class is challenging without creating a dedicated
       "sub-hierarchy" of Estimators to accommodate the variance in loss flows.
       For instance, with a particular Estimator, it might be perfectly natural
       to train it using a single standard MSE, *or* a weighted combination of
       two session-specific loss terms, *or* via some other loss pattern.
       Accommodating those options canonically within a single Estimator
       definition would require a very general initialization scheme during
       construction, or a large conditional supporting each scheme explicitly,
       or Estimator subclasses for each loss scheme exposing setting-specifics
       parameters (e.g., the loss combination weights). None of those
       approaches are ideal or reusable; that's the problem the ``Loss``
       hierarchy tries to address.

    The objective values returned by stages are called loss terms. These do
    not have to correspond one-to-one with the criterion components used
    inside those stages.
    """

    @abstractmethod
    def flow(self, apply: Apply[D, E, V]) -> None:
        """Loss flow.

        General idea: collect up and iterate over the LossStage functions in
        the class. These methods should be viewable as callables with a
        signature like LossStage.
        """
        ...

    @abstractmethod
    def reporting_statistics(
        self, data: D, value: V, term: int
    ) -> tuple[float, float]:
        """Loss value standardization for reporting.

        This method returns a numerator and denominator term indicative of an
        aggregated loss value and a normalization factor, respectively. This is
        a separate preparation stage than the formally emitted loss values used
        for optimization. This allows us to independently recover a
        standardized notion of "average score" during model evaluation across
        batches without constraining the reduction strategy used by the loss
        flow itself.

        For instance, one could provide a loss component where
        ``MSELoss(reduction="sum")`` (which for the record does betray the
        notion of *mean* squared error, but it's allowed), but for the sake of
        reporting, we want the average loss. The sum aggregate can be used
        during optimization, and the proper average is a transform provided by
        this method for ``Trainer`` records.

        For element-wise losses over batch examples,
        ``reduction=mean`` and ``reduction=sum`` imply transparent aggregations
        of loss terms with recoverable numerators and denominators. For other
        losses (e.g., ``nn.CrossEntropyLoss``), one has to further specialize
        this method given the class-weighted balancing that takes place during
        reduction.

        Parameters:
            value: raw objective value returned by the stage
            term: zero-based stage index, for term-specific reductions
            data: batch used to compute the term
        """
        ...
