"""Backend-independent layout for a multilayer perceptron."""

from collections.abc import Sequence


def dense_layer_widths(
    input_dim: int, hidden_dims: Sequence[int], output_dim: int
) -> tuple[tuple[int, int], ...]:
    """Return the input and output widths for each affine layer."""
    widths = (input_dim, *hidden_dims, output_dim)
    return tuple(zip(widths[:-1], widths[1:], strict=True))
