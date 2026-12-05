"""Torch RNG and tensor placement helpers."""

from typing import SupportsInt
from contextlib import contextmanager, AbstractContextManager
from collections.abc import Generator

import torch
from torch.utils import _pytree as pytree

from trainlib.utils.session import seed_host, preserve_host_rng_state


def configure_worker_threads(threads: int) -> None:
    """Set native Torch thread counts for one spawned worker."""
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def seed_torch(seed: int) -> None:
    """Seed Torch and select deterministic cuDNN algorithms when available."""
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_session(seed: SupportsInt | None = None) -> None:
    """Seed host and Torch RNGs together."""
    if seed is None:
        seed = int(torch.randint(1000000, size=(1,)).item())
    value = int(seed)
    seed_host(value)
    seed_torch(value)


@contextmanager
def preserve_rng_state() -> Generator[None]:
    """Restore host and Torch RNG streams on exit."""
    with preserve_host_rng_state(), preserve_torch_rng_state():
        yield


def preserve_torch_rng_state() -> AbstractContextManager[None]:
    """Restore Torch RNG streams on exit."""
    return torch.random.fork_rng()


def ensure_same_device[T](tree: T, device: str) -> T:
    """Move tensor leaves to the requested device."""
    return pytree.tree_map(
        lambda x: x.to(device) if isinstance(x, torch.Tensor) else x,
        tree,
    )
