import random
from typing import SupportsInt
from contextlib import contextmanager, AbstractContextManager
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


def seed_all_backends(seed: SupportsInt | None = None) -> None:
    """Seed Python, NumPy, and Torch for existing Torch callers."""
    from trainlib.backends.torch.session import seed_session

    seed_session(seed)


def preserve_rng_state() -> AbstractContextManager[None]:
    """Preserve Python, NumPy, and Torch RNGs for existing Torch callers."""
    from trainlib.backends.torch.session import preserve_rng_state as preserve

    return preserve()


def ensure_same_device[T](tree: T, device: str) -> T:
    """Move tensors for existing Torch callers."""
    from trainlib.backends.torch.session import ensure_same_device as move

    return move(tree, device)
