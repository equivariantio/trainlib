"""Base class for trainable ``jax`` models."""

from abc import ABCMeta, abstractmethod

from jax import Array
from flax import nnx

from trainlib.estimator import (
    Estimator,
    SupervisedEstimator,
    AdversarialEstimator,
    UnsupervisedEstimator,
)
from trainlib.objective import (
    ObjectiveData,
    SupervisedObjectiveData,
    UnsupervisedObjectiveData,
)


class _ModuleMeta(type(nnx.Module), ABCMeta):
    """NNX abstract estimator metaclass."""


class JaxEstimator[D: ObjectiveData](
    nnx.Module, Estimator[D, Array], metaclass=_ModuleMeta
):
    """JAX ``Estimator`` base class."""

    @abstractmethod
    def __call__(self, data: D) -> tuple[Array, ...]: ...

    def set_epoch(self, epoch: int) -> None:
        """Override for epoch-dependent model schedules."""
        del epoch


class UnsupervisedJaxEstimator[D: UnsupervisedObjectiveData[Array]](
    JaxEstimator[D], UnsupervisedEstimator[D, Array]
): ...


class SupervisedJaxEstimator[D: SupervisedObjectiveData[Array, Array]](
    UnsupervisedJaxEstimator[D], SupervisedEstimator[D, Array]
): ...


class AdversarialJaxEstimator[D: SupervisedObjectiveData[Array, Array]](
    SupervisedJaxEstimator[D], AdversarialEstimator[D, Array]
):
    """NNX adversarial model base with two component submodels."""

    def __init__(
        self, estimator_a: JaxEstimator, estimator_b: JaxEstimator
    ) -> None:
        super().__init__(estimator_a, estimator_b)
