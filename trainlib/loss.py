from abc import ABC, abstractmethod
from typing import Unpack
from collections.abc import Generator

from torch import Tensor

from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveKwargs
from trainlib.utils.type import LossComp


class Loss[Kw: ObjectiveKwargs](ABC):
    """
    Loss template built around an Estimator structure.

    Loss classes work from the exposed computational API of a given Estimator.
    They embody the skeleton of a loss "flow," with precise operations
    remaining specifiable by the user depending on task. In this sense, Loss
    definitions are parametrizable up to their operational internals; it is
    more of the structure that *supports* a class of losses rather than a
    concrete loss itself.

    The intended general form is to accept an estimator and a collection of
    to-be-initialized-loss callables, and have the Loss class be responsible
    for mapping data through/combine the estimator outputs and loss operators.

    Method override guide:

    - ``__init__``: handle any parameterized scheme desired (on top of the
      required ``estimator``). Any loss components (i.e., concrete torch losses
      of type ``LossComp``) should be *constructed here*.
    - ``__call__``: implement the computational loss flow. This is the actual
      sequence of pushing values through the loss operators, and any other
      transformations, before yielding the (possible sequence of) loss values.
    - ``.components``: should collect up all loss components (which should
      formally be ``nn.Modules``) and return them in a tuple. Any such
      components can be held in whatever structures/variables you'd like for
      any other usage throughout the class, but here they need to be explicitly
      wrapped up so ``.to`` can see all objects that need to be moved between
      devices.

    .. Development note on decoupling losses from ``Estimators``:

       Estimators could define and include their own loss flow within the
       class, and indeed allow specifying various loss operators. However,
       decoupling in this manner allows Estimators to leverage not just various
       losses but various *loss flows*, where a loss flow is something like a
       particular shape with holes for concrete loss operators. Providing that
       level of flexibility within the Estimator class is challenging without
       creating a dedicated "sub-hierarchy" of Estimators to accommodate the
       variance in loss flows. For instance, with a particular Estimator, it
       might be perfectly natural to train it using a single standard MSE, *or*
       a weighted combination of session-specific two loss terms, *or* via some
       other loss pattern. Accommodating those options canonically within a
       single Estimator definition would require a very general initialization
       scheme during construction, or Estimator subclasses for each loss scheme
       exposing setting-specifics parameters (e.g., the loss combination
       weights).
    """ 

    def __init__(self, estimator: Estimator[Kw]) -> None:
        """
        Note: any loss components should be constructed here so that they
        remain persistent throughout the lifetime of the object.
        """
        self.estimator = estimator

    @abstractmethod
    def __call__(self, **kwargs: Unpack[Kw]) -> Generator[Tensor]:
        """
        Compute the loss flow.

        This method should be the place where incoming batch data is passed to
        the estimator (possibly beyond just its `forward` call) and its outputs
        are used together with other batch context within provided loss
        operations.

        For instance, a simple supervised loss pattern might be parameterized
        around an arbitrary operator, invoking it directly on estimator outputs
        and batch labels:

        .. code-block: python

            class SupervisedLoss[Kw: SupervisedLossKwargs](Loss[Kw]):
                def __init__(
                    self,
                    estimator: SupervisedEstimator[Kw]],
                    criterion: Callable[..., Tensor]
                ) -> None:
                    self.estimator = estimator
                    self.criterion = criterion

                def __call__(self, **kwargs: Unpack[Kw]):
                    output = self.estimator(**kwargs)
                    labels = kwargs["labels"]
                    yield self.criterion(predicted, labels)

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

    @property
    @abstractmethod
    def components(self) -> tuple[LossComp, ...]:
        """
        Return all loss components.

        Note: this could be private, but I've left it public to mirror the
        structure of the ``Optimizer`` class, which needs to be publicly
        returned its ``torch`` components via a method of the same name.
        """
        ...

    def to(self, device: str) -> "Loss":
        for component in self.components:
            if any(p.requires_grad for p in component.parameters()):
                raise ValueError(
                    "Trainable parameters requires optimizer selection."
                )
            component.to(device)
        return self
