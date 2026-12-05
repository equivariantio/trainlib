from abc import ABC, abstractmethod
from typing import Unpack
from collections.abc import Iterable

import numpy as np
from domainlib.domain import SequenceDomain
from domainlib.dataset import TupleDataset, DatasetKwargs


class RandomXYDataset[A](TupleDataset[A], ABC):
    def __init__(
        self,
        num_samples: int,
        input_dim: int,
        output_dim: int,
        **kwargs: Unpack[DatasetKwargs],
    ) -> None:
        """Simple supervised randomly generated in-memory dataset.

        Note that the primary purpose of this dataset is positional rather than
        functional. It can be used as a toy setup for sample run demos, but it
        serves as a base for the package-provided dataset registry examples.
        Other entries there should be externally supplied
        via the plugin ecosystem and build on the ``domainlib.Dataset`` base.
        """
        inputs = self._normal(num_samples, input_dim)
        labels = self._normal(num_samples, output_dim)
        super().__init__(
            SequenceDomain(list(zip(inputs, labels, strict=True))), **kwargs
        )

    @abstractmethod
    def _normal(self, count: int, width: int) -> Iterable[A]:
        """Draw an iterable of independent standard normal rows."""
        ...


class NumpyRandomXYDataset(RandomXYDataset[np.ndarray]):
    """Generate random input and target rows as NumPy arrays."""

    def _normal(self, count: int, width: int) -> np.ndarray:
        return np.random.standard_normal((count, width)).astype(np.float32)
