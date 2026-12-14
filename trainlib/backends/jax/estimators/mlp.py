"""JAX-based multi-layer perceptron."""

from collections.abc import Callable, Sequence

from jax import Array
from flax import nnx

from trainlib.objective import SupervisedObjectiveData
from trainlib.estimators.mlp import dense_layer_widths
from trainlib.backends.jax.estimator import SupervisedJaxEstimator


class MLP[D: SupervisedObjectiveData[Array, Array]](SupervisedJaxEstimator[D]):
    """Base multi-layer perceptron (MLP) architecture from JAX constructs."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int] = (),
        *,
        rngs: nnx.Rngs,
        norm_layer: Callable[[int], nnx.Module] | None = None,
        activation_fn: Callable[[Array], Array] = nnx.relu,
        bias: bool = True,
        dropout: float = 0.0,
    ) -> None:
        layers: list[Callable] = []
        widths = dense_layer_widths(input_dim, hidden_dims, output_dim)
        for width, hidden_width in widths[:-1]:
            layers.append(
                nnx.Linear(width, hidden_width, use_bias=bias, rngs=rngs)
            )
            if norm_layer is not None:
                layers.append(norm_layer(hidden_width))

            layers.append(activation_fn)
            if dropout:
                layers.append(nnx.Dropout(dropout, rngs=rngs))

        layers.append(nnx.Linear(*widths[-1], use_bias=bias, rngs=rngs))
        self.net = nnx.Sequential(*layers)

    def __call__(self, data: D) -> tuple[Array, ...]:
        """Evaluate the network on the objective inputs."""
        return (self.net(data["inputs"]),)
