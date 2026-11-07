import random
from contextlib import contextmanager
from collections.abc import Generator

import numpy as np
import torch
from torch import Tensor
from torch.utils import _pytree as pytree


def seed_all_backends(seed: int | Tensor | None = None) -> None:
    """Sets all python, numpy and pytorch seeds."""
    if seed is None:
        seed = int(torch.randint(1000000, size=(1,)))
    else:
        seed = int(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@contextmanager
def preserve_rng_state() -> Generator[None]:
    """Restore Python, numpy, and torch RNG streams after context behavior.

    This scope doesn't itself seed backends, but records the RNG state at
    invocation and restores it after the context is closed. The primary
    idiomatic pattern here is to apply backend seeding, then wrap any process
    that may consume global randomness in this context so that the RNG state is
    restored for any subsequent consumers. This is mostly helpful for cleaning
    up the otherwise scattered backend seeding calls that are needed for small,
    local, randomness-consuming preparation steps (like loading cached models
    or preparing a dataset). In a given scope, the "final consumer" of the RNG
    state doesn't need to use this context.
    """
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng():
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def ensure_same_device[T](tree: T, device: str) -> T:
    return pytree.tree_map(
        lambda x: x.to(device) if isinstance(x, torch.Tensor) else x,
        tree,
    )
