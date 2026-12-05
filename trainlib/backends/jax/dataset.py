"""Example dataset backed by JAX arrays."""

import numpy as np
from jax import Array, random

from trainlib.datasets.memory import RandomXYDataset


class JaxRandomXYDataset(RandomXYDataset[Array]):
    def _normal(self, count: int, width: int) -> Array:
        seed = int(np.random.randint(2**32, dtype=np.uint32))
        return random.normal(random.key(seed), (count, width))
