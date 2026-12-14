"""Explicit RNG construction for NNX components."""

from jax import random
from flax import nnx


def jax_rngs(seed: int, *, stream: int | None = None) -> nnx.Rngs:
    """Create NNX RNGs from a run seed and an optional component index."""
    key = random.key(seed)
    if stream is not None:
        key = random.fold_in(key, stream)
    return nnx.Rngs(key)
