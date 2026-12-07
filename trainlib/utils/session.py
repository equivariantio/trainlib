import random
from contextlib import contextmanager
from collections.abc import Generator

import numpy as np


def seed_host(seed: int) -> None:
    """Seed the global Python and NumPy RNG streams."""
    random.seed(seed)
    np.random.seed(seed)


@contextmanager
def preserve_host_rng_state() -> Generator[None]:
    """Restore the global Python and NumPy RNG streams on exit."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
