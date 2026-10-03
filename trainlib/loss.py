from abc import ABC, abstractmethod
from typing import Self, Unpack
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

    Construction configures the loss components. Trainer binds the estimator
    after placing it on its device. The loss flow then accesses that model
    through ``self.estimator``. Binding selects the model; ``to`` separately
    places the loss components and their buffers on the desired device.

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

    def __init__(self) -> None:
        self._estimator: Estimator[Kw] | None = None
        self.training = True

    @property
    def estimator(self) -> Estimator[Kw]:
        if self._estimator is None:
            raise RuntimeError("Bind the loss to an estimator before computing it")
        return self._estimator

    def bind(self, estimator: Estimator[Kw]) -> Self:
        """
        Bind an estimator to this flow without recreating loss components.

        Rebinding the same model has no effect, but a different model requires
        a new ``Loss`` instance to avoid state transfer conflicts.
        """
        if self._estimator is not None and self._estimator is not estimator:
            raise ValueError("Loss is already bound to a different estimator")
        self._estimator = estimator
        return self

    def train(self, mode: bool = True) -> Self:
        """
        Set the mode for loss components.
        """
        for component in self.components:
            component.train(mode)
        self.training = mode
        return self

    def eval(self) -> Self:
        return self.train(False)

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

    def to(self, device: str) -> Self:
        for component in self.components:
            if any(p.requires_grad for p in component.parameters()):
                raise ValueError(
                    "Trainable parameters requires optimizer selection."
                )
            component.to(device)
        return self
