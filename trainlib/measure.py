from abc import ABC, abstractmethod
from typing import Any, Self
from collections.abc import Mapping

from torch import nn

from trainlib.record import RecordChannel
from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveData

# Q: is Measure a RecordChannel? __call__ is sort of a reduce/report

class Measure[D: ObjectiveData, R](ABC):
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

    The channel defines how recorded return values are reduced, reported and
    serialized. Pass a shared RecordChannel handle for those behaviors; the
    default channel retains raw values without prescribing an aggregation.
    """

    def __init__(
        self, *, channel: RecordChannel[R, Any] | None = None
    ) -> None:
        self._estimator: Estimator[D] | None = None
        self.channel = (
            channel
            if channel is not None
            else RecordChannel[R, Any]("measure")
        )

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
    def __call__(self, data: D) -> R:
        """
        Compute the measure flow.
        """
        ...


class TorchMeasure[D: ObjectiveData, R](Measure[D, R]):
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
        *,
        channel: RecordChannel[R, Any] | None = None,
    ) -> None:
        super().__init__(channel=channel)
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
