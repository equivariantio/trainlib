from abc import ABC, abstractmethod

from trainlib.estimator import Estimator
from trainlib.objective import ObjectiveData


class Measure[D: ObjectiveData, E: Estimator, V, **P](ABC):
    """Callable observation of an estimator.

    A ``Measure`` represents one observation. ``P`` describes any auxiliary
    arguments. Trainers use an empty parameter list for measurements that
    only receive the batch and the estimator.

    The return type ``V`` describes observations. Recording workflows supply
    a compatible Channel separately; the Measure does not own that policy.
    """

    @abstractmethod
    def __call__(
        self, data: D, estimator: E, /, *args: P.args, **kwargs: P.kwargs
    ) -> V:
        """Compute the measure flow using the given estimator and data."""
        ...
