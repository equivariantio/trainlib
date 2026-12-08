"""JAX estimator constructs for recurrent modeling."""

from collections.abc import Sequence

import jax.numpy as jnp
from jax import Array
from flax import nnx

from trainlib.objective import SupervisedObjectiveData
from trainlib.backends.jax.estimator import SupervisedJaxEstimator
from trainlib.backends.jax.estimators.modules import TDNNLayer


def _channel_last(inputs: Array, input_dim: int) -> Array:
    if inputs.ndim != 3 or inputs.shape[1] != input_dim:
        raise ValueError("Expected inputs shaped [batch, input_dim, time]")

    if not inputs.shape[2]:
        raise ValueError("Expected at least one time step")

    return jnp.swapaxes(inputs, 1, 2)


class _LSTMEncoder(nnx.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        bidirectional: bool,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        if min(input_dim, hidden_dim, num_layers) < 1:
            raise ValueError(
                "LSTM dimensions and layer count must be positive"
            )

        self.input_dim = input_dim
        self.bidirectional = bidirectional
        self.output_dim = hidden_dim * (2 if bidirectional else 1)
        self.project = nnx.Linear(input_dim, hidden_dim, rngs=rngs)
        widths = (hidden_dim,) + (self.output_dim,) * (num_layers - 1)
        self.layers = nnx.List(
            self._layer(width, hidden_dim, rngs) for width in widths
        )

    def _layer(
        self, width: int, hidden_dim: int, rngs: nnx.Rngs
    ) -> nnx.RNN | nnx.Bidirectional:
        forward = nnx.RNN(nnx.OptimizedLSTMCell(width, hidden_dim, rngs=rngs))
        if not self.bidirectional:
            return forward

        backward = nnx.RNN(nnx.OptimizedLSTMCell(width, hidden_dim, rngs=rngs))
        return nnx.Bidirectional(forward, backward)

    def __call__(self, inputs: Array) -> tuple[Array, Array, Array]:
        sequence = jnp.tanh(
            self.project(_channel_last(inputs, self.input_dim))
        )
        carries = []
        for layer in self.layers:
            carry, sequence = layer(sequence, return_carry=True)
            carries.extend(carry if self.bidirectional else (carry,))

        cells, hidden = zip(*carries, strict=True)
        return sequence[:, -1], jnp.stack(hidden), jnp.stack(cells)


class LSTM[D: SupervisedObjectiveData[Array, Array]](
    SupervisedJaxEstimator[D]
):
    """JAX LSTM base class."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 4,
        bidirectional: bool = False,
        verbose: bool = True,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        if output_dim < 1:
            raise ValueError("LSTM output_dim must be positive")

        self.encoder = _LSTMEncoder(
            input_dim, hidden_dim, num_layers, bidirectional, rngs=rngs
        )
        self.head = nnx.Linear(self.encoder.output_dim, output_dim, rngs=rngs)
        if verbose:
            self.log_arch()

    def __call__(self, data: D) -> tuple[Array, Array, Array]:
        """Return prediction, hidden state, and cell state arrays."""
        features, hidden, cells = self.encoder(data["inputs"])
        return self.head(features), hidden, cells


class MultiheadLSTM[D: SupervisedObjectiveData[Array, Array]](
    SupervisedJaxEstimator[D]
):
    """Multi-head LSTM predicting a primary and set of auxiliary targets."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 4,
        bidirectional: bool = False,
        head_dims: Sequence[int] | None = None,
        verbose: bool = True,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.head_dims = tuple(head_dims or ())
        if min((output_dim, *self.head_dims)) < 1:
            raise ValueError(
                "LSTM output and head dimensions must be positive"
            )
        self.encoder = _LSTMEncoder(
            input_dim, hidden_dim, num_layers, bidirectional, rngs=rngs
        )
        width = self.encoder.output_dim
        self.head = nnx.Linear(width, output_dim, rngs=rngs)
        self.auxiliary_heads = nnx.List(
            nnx.Linear(width, size, rngs=rngs) for size in self.head_dims
        )
        if verbose:
            self.log_arch()

    def __call__(self, data: D) -> tuple[Array, Array]:
        """Return primary and auxiliary predictions in order."""
        features, _, _ = self.encoder(data["inputs"])
        prediction = self.head(features)
        auxiliary = (
            jnp.concatenate(
                [head(features) for head in self.auxiliary_heads], axis=-1
            )
            if self.auxiliary_heads
            else prediction[:, :0]
        )
        return prediction, auxiliary


class _ConvGRUBlock(nnx.Module):
    def __init__(
        self,
        width: int,
        gru_dim: int,
        conv_dim: int,
        kernel_size: int,
        dilation: int,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.gru = nnx.RNN(nnx.GRUCell(width, gru_dim, rngs=rngs))
        self.conv = TDNNLayer(
            width + gru_dim, conv_dim, kernel_size, dilation, rngs=rngs
        )

    def __call__(self, inputs: Array) -> Array:
        hidden = jnp.concatenate((inputs, self.gru(inputs)), axis=-1)
        convolved = jnp.clip(self.conv(hidden), -1.0, 1.0)
        return jnp.concatenate((hidden, convolved), axis=-1)


class ConvGRU[D: SupervisedObjectiveData[Array, Array]](
    SupervisedJaxEstimator[D]
):
    """ConvGRU base, stacking densely GRU and temporal convolution blocks."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        temporal_dim: int,
        gru_dim: int = 64,
        conv_dim: int = 96,
        num_layers: int = 4,
        conv_kernel_sizes: Sequence[int] | None = None,
        conv_dilations: Sequence[int] | None = None,
        verbose: bool = True,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        if (
            min(
                input_dim,
                output_dim,
                temporal_dim,
                gru_dim,
                conv_dim,
                num_layers,
            )
            < 1
        ):
            raise ValueError(
                "ConvGRU dimensions and layer count must be positive"
            )

        kernels = (
            (4,) * num_layers
            if conv_kernel_sizes is None
            else conv_kernel_sizes
        )
        dilations = (
            ((1,) + (2,) * (num_layers - 1))
            if conv_dilations is None
            else conv_dilations
        )
        if len(kernels) != num_layers or len(dilations) != num_layers:
            raise ValueError(
                "Provide one convolution kernel and dilation per layer"
            )

        self.input_dim = input_dim
        self.temporal_dim = temporal_dim
        self.project = TDNNLayer(input_dim, gru_dim, 1, pad=False, rngs=rngs)
        width = gru_dim
        self.blocks = nnx.List([])
        for kernel_size, dilation in zip(kernels, dilations, strict=True):
            self.blocks.append(
                _ConvGRUBlock(
                    width, gru_dim, conv_dim, kernel_size, dilation, rngs=rngs
                )
            )
            width += gru_dim + conv_dim

        self.receptive_field = sum(
            block.conv.receptive_field for block in self.blocks
        )
        self.head = TDNNLayer(
            width, output_dim, temporal_dim, pad=False, rngs=rngs
        )
        if verbose:
            self.log_arch()

    def __call__(self, data: D) -> tuple[Array]:
        """Return predictions with one position per readout window."""
        inputs = _channel_last(data["inputs"], self.input_dim)
        if inputs.shape[1] < self.temporal_dim:
            raise ValueError(
                "ConvGRU needs at least temporal_dim input time steps"
            )

        hidden = jnp.tanh(self.project(inputs))
        for block in self.blocks:
            hidden = block(hidden)

        return (jnp.swapaxes(self.head(hidden), 1, 2),)
