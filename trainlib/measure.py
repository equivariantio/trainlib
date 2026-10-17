from abc import ABC, abstractmethod
from typing import Self
from collections.abc import Mapping

from torch import nn

from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveData


class Measure[D: ObjectiveData, V](ABC):
    """
    Measure base built around an Estimator structure.

    The notion of a ``Measure`` was conceived primarily to generalize the role
    of ``Loss``. Losses formally commit to a generator pattern to match
    optimization flow in the ``Trainer``, but we also want a similar construct
    for allowing more general measurement of model performance. That generally
    entails a less constrained output strategy (don't need to require a
    generator), tensors don't need to be produced, and internals need not be
    built from PyTorch modules. ``Measure`` is just the class structure that
    pops up as we relax those assumptions; I think that's the best way to
    contextualize its origin.

    Measures are the formal constructs we use to shape observations we want to
    make over ``Estimator`` behaviors. As such, they need not be involved in
    the optimization process of an ``Estimator`` during training; that's
    reserved explicitly for ``Loss``. They nevertheless remain useful as the
    shell of all auxiliary measurement that takes place in the ``Trainer``.

    The return type ``V`` describes observations. Recording workflows supply
    a compatible Channel separately; the Measure does not own that policy.
    """

    def __init__(self) -> None:
        self._estimator: Estimator[D] | None = None

    @property
    def estimator(self) -> Estimator[D]:
        if self._estimator is None:
            raise RuntimeError(
                "Bind the measure to an estimator before computing it"
            )
        return self._estimator

    def bind(self, estimator: Estimator[D]) -> Self:
        """
        Bind an estimator to this flow without recreating its state.

        Rebinding the same model has no effect, but a different model requires
        a new ``Measure`` instance to avoid state transfer conflicts.
        """
        if self._estimator is not None and self._estimator is not estimator:
            raise ValueError(
                "Measure is already bound to a different estimator"
            )
        self._estimator = estimator
        return self

    @abstractmethod
    def __call__(self, data: D) -> V:
        """
        Compute the measure flow.
        """
        ...


class TorchMeasure[D: ObjectiveData, V](Measure[D, V]):
    """
    Measure with state managed as an ``nn.Module``.

    Note: Measures shouldn't formally be used as part of an optimization
    process (at least not without further specialization as a ``Loss``), but we
    implement mode control (train/eval) provided ``nn.Modules`` are involved
    (i.e., there *could* be trainable parameters in train mode). This is also
    explicitly useful for later subclasses, like ``Loss``, which may themselves
    contain tunable hyperparameters.
    """

    def __init__(
        self,
        module_map: Mapping[str, nn.Module],
    ) -> None:
        super().__init__()
        self.modules = nn.ModuleDict(module_map)

    @property
    def training(self) -> bool:
        return self.modules.training

    def to(self, *args, **kwargs) -> Self:
        self.modules.to(*args, **kwargs)
        return self

    def train(self, mode: bool = True) -> Self:
        self.modules.train(mode)
        return self

    def eval(self) -> Self:
        return self.train(False)
