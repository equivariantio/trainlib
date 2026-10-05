from abc import abstractmethod
from typing import Unpack
from collections.abc import Generator

from torch import Tensor

from trainlib.measure import TorchMeasure
from trainlib.objective import UnsupervisedObjectiveKwargs


class Loss[Kw: UnsupervisedObjectiveKwargs](
    TorchMeasure[Kw, Generator[Tensor, None, None]]
):
    """
    Base nominal loss class.

    Loss classes work from the exposed computational API of a given Estimator.
    They embody the skeleton of a loss "flow," with precise operations
    remaining specifiable by the user depending on task. In this sense, Loss
    definitions are parametrizable up to their operational internals; it is
    more of the structure that *supports* a class of losses rather than a
    concrete loss itself.

    Method override guide:

    - ``__init__``: call the base initializer and configure the loss flow.
      Any loss components (i.e., concrete torch losses
      of type ``LossComp``) should be *constructed here*.
    - ``__call__``: implement the computational loss flow. This is the actual
      sequence of pushing values through the loss operators, and any other
      transformations, before yielding the (possible sequence of) loss values.
      This can only be called once an estimator has been bound with
      ``.bind()``.
    - ``.components``: should collect up all loss components (which should
      formally be ``nn.Modules``) and return them in a tuple. Any such
      components can be held in whatever structures/variables you'd like for
      any other usage throughout the class, but here they need to be explicitly
      wrapped up so ``.to`` can see all objects that need to be moved between
      devices.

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

    Note that this class should not house loss operation implementations, but
    instead serves as an orchestration layer for *using* nn.Module loss
    operators together with Estimators.

    ``Measures`` establish that flow in the most generic sense, with no PyTorch
    involvement explicitly declared. ``TorchMeasures`` provide a clear API for
    getting any needed nn.Module pieces into a ``Measure`` context, and allow
    them be used with standard PyTorch-style lifecycle methods (to/train/eval).
    ``Losses`` are effectively ``TorchMeasures`` with the particular aim of
    enforcing the Trainer's intended use-site optimization logic (through the
    generator ``__call__``) and provides a nominal root for the hierarchy of
    classes that can be used in that role.

    Note that none of these constructs are formulated at the same level of
    abstraction as an nn.Module object; they are fundamentally still *wrappers*
    around such structures. So ``Loss`` isn't positionally a serviceable base
    class for something like ``nn.MSELoss``, but instead for a
    Trainer-compatible pattern that could *call* ``nn.MSELoss`` over provided
    batch data and outputs from a bound ``Estimator``. All in all: it doesn't
    attempt to step on the toes of ``nn.Modules``, nor is it purely a vacuous
    wrapper. It's like an "applicative wrapper" that helps embody specific
    usage patterns of models and losses (typically glued by a common objective
    type) and allow pipelines like ``Trainer.train()`` to remain generic over
    those specifics.

    .. admonition:: Terminology note

        Across the package:

        - We generally refer to any concrete PyTorch loss instances inside a
          ``Loss`` context as "loss components"
        - The outputs yielded by the core ``Loss.__call__`` generator are
          generally referred to "loss terms"

        Loss "components" and "terms" are not strictly aligned; each term
        need not originate from a dedicated component.
    """

    @abstractmethod
    def reporting_statistics(
        self, value: Tensor, term: int, **kwargs: Unpack[Kw]
    ) -> tuple[float, float]:
        """
        Loss value standardization for reporting.

        This default implementation is built around an assumption that loss
        components operate element-wise.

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

        Note that the following implementation covers most PyTorch losses (of
        type ``LossComp``) that measure element-wise over batch examples;
        ``reduction=mean`` and ``reduction=sum`` imply transparent aggregations
        of loss terms with recoverable numerators and denominators. For other
        losses (e.g., ``nn.CrossEntropyLoss``), one has to further specialize
        this method given the class-weighted balancing that takes place during
        reduction.

        Parameters:
            value: raw yielded loss tensor
            term: integer order of the yielded loss term (e.g., if the
                ``Loss`` generator yields 3 terms and ``value`` is the 2nd
                yielded value, we should have ``term=1``). This allows
                tailoring specific reporting stats if individually yielded
                loss terms have varying reduction strategies.
        """
        
        # simple losses yield only one term
        del term

        inputs = kwargs["inputs"]
        weight = float(inputs.shape[0])

        reduction = getattr(self.modules["criterion"], "reduction", "mean")
        if reduction not in {"mean", "sum"}:
            raise ValueError(
                "Override reporting_statistics for this criterion reduction"
            )

        total = value.detach().item()
        if reduction == "mean":
            total = total * weight

        return total, weight

    @abstractmethod
    def __call__(self, **kwargs: Unpack[Kw]) -> Generator[Tensor, None, None]:
        """
        Compute the loss terms.

        This method should be the place where incoming batch data is passed to
        the estimator (possibly beyond just its ``forward`` call) and its
        outputs are used together with other batch context within provided loss
        operations.

        For instance, a simple supervised loss pattern might be parameterized
        around an arbitrary operator, invoking it directly on estimator outputs
        and batch labels:

        .. code-block: python

            class SupervisedLoss[Kw: SupervisedLossKwargs](Loss[Kw]):
                def __init__(
                    self,
                    criterion: LossComp
                ) -> None:
                    super().__init__()
                    self.criterion = criterion

                def __call__(self, **kwargs: Unpack[Kw]):
                    output = self.estimator(**kwargs)[0]
                    labels = kwargs["labels"]
                    yield self.criterion(output, labels)

        Note that the method itself implements a generator, yielding possibly
        many loss values in sequence (allowing later terms to be computed using
        estimator parameters that've been updated according to earlier terms).
        This supports multi-objective estimator setups; for instance, in a
        GAN-like setup, one might first emit the D-loss, update D parameters,
        then compute the G-loss (which *depends* on the updated D parameters).
        Such a scheme is not otherwise possible without bringing the
        intermediate parameter update "in house" (breaking a separation of
        duties with the train loop).
        """
        ...
