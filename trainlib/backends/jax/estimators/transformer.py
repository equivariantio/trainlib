"""NNX transformer encoder for supervised sequence prediction."""

from typing import Literal

import jax.numpy as jnp
from jax import Array
from flax import nnx
from jax.core import Tracer

from trainlib.estimators.sequence import (
    SequenceObjectiveData as BaseSequenceObjectiveData,
)
from trainlib.estimators.sequence import (
    sinusoidal_position_encoding,
)
from trainlib.backends.jax.estimator import SupervisedJaxEstimator


class SequenceObjectiveData(BaseSequenceObjectiveData[Array]):
    """Sequence forecasting objective with optional masking."""


class _EncoderLayer(nnx.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        hidden_dim: int,
        dropout: float,
        activation: Literal["relu", "gelu"],
        norm_first: bool,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.activation = activation
        self.norm_first = norm_first
        initialize = nnx.initializers.xavier_uniform()
        self.attention = nnx.MultiHeadAttention(
            heads,
            width,
            dropout_rate=dropout,
            broadcast_dropout=False,
            deterministic=False,
            decode=False,
            kernel_init=initialize,
            rngs=rngs,
        )
        self.attention_norm = nnx.LayerNorm(width, epsilon=1e-5, rngs=rngs)
        self.feedforward_norm = nnx.LayerNorm(width, epsilon=1e-5, rngs=rngs)
        self.widen = nnx.Linear(
            width, hidden_dim, kernel_init=initialize, rngs=rngs
        )
        self.narrow = nnx.Linear(
            hidden_dim, width, kernel_init=initialize, rngs=rngs
        )
        self.dropout = nnx.Dropout(dropout, rngs=rngs)

    def _feedforward(self, inputs: Array) -> Array:
        hidden = self.widen(inputs)
        hidden = (
            nnx.relu(hidden)
            if self.activation == "relu"
            else nnx.gelu(hidden, approximate=False)
        )
        return self.dropout(self.narrow(self.dropout(hidden)))

    def __call__(self, inputs: Array, mask: Array | None) -> Array:
        if self.norm_first:
            message = self.attention(self.attention_norm(inputs), mask=mask)
            hidden = inputs + self.dropout(message)
            return hidden + self._feedforward(self.feedforward_norm(hidden))

        message = self.attention(inputs, mask=mask)
        hidden = self.attention_norm(inputs + self.dropout(message))
        return self.feedforward_norm(hidden + self._feedforward(hidden))


def _valid_padding(padding: Array, shape: tuple[int, ...]) -> Array:
    if padding.dtype != jnp.bool_ or padding.shape != shape:
        raise ValueError("padding_mask must be boolean [batch, time]")

    interior = jnp.any(padding[:, :-1] & ~padding[:, 1:], axis=1)
    valid = ~(padding[:, 0] | interior)
    if not isinstance(valid, Tracer) and not bool(jnp.all(valid)):
        raise ValueError("Require nonempty sequences w/ right-padding")

    return valid


class SequenceTransformer[D: SequenceObjectiveData](SupervisedJaxEstimator[D]):
    """Transformer base, encoding context w/ optional causal attn and padding.

    Inputs have shape ``[batch, time, input_dim]``, and pooling by
    last/first/mean gives ``[batch, output_dim]``. ``none`` gives per-token
    outputs with zeros at padded tokens. Invalid padding rows yield NaNs under
    compilation so the ``Trainer``'s finite-loss check rejects the batch.
    """

    def __init__(
        self,
        input_dim: int = 1,
        output_dim: int = 1,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_length: int = 128,
        pooling: Literal["last", "first", "mean", "none"] = "last",
        causal: bool = False,
        positional_encoding: bool = True,
        activation: Literal["relu", "gelu"] = "gelu",
        norm_first: bool = True,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        if (
            min(
                input_dim,
                output_dim,
                d_model,
                nhead,
                num_layers,
                dim_feedforward,
                max_length,
            )
            < 1
        ):
            raise ValueError("Model dimensions/layer counts must be positive")
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if pooling not in {"last", "first", "mean", "none"}:
            raise ValueError("pooling must be last, first, mean, or none")
        if activation not in {"relu", "gelu"}:
            raise ValueError("activation must be relu or gelu")

        self.input_dim = input_dim
        self.max_length = max_length
        self.pooling = pooling
        self.causal = causal
        self.input_projection = nnx.Linear(input_dim, d_model, rngs=rngs)
        self.dropout = nnx.Dropout(dropout, rngs=rngs)
        self.layers = nnx.List(
            _EncoderLayer(
                d_model,
                nhead,
                dim_feedforward,
                dropout,
                activation,
                norm_first,
                rngs=rngs,
            )
            for _ in range(num_layers)
        )
        self.norm = nnx.LayerNorm(d_model, epsilon=1e-5, rngs=rngs)
        self.head = nnx.Linear(d_model, output_dim, rngs=rngs)
        self.position_encoding = (
            nnx.Variable(
                jnp.asarray(sinusoidal_position_encoding(max_length, d_model))
            )
            if positional_encoding
            else None
        )

    def _predict(self, hidden: Array, padding: Array | None) -> Array:
        if self.pooling == "none":
            prediction = self.head(hidden)
            return (
                prediction
                if padding is None
                else jnp.where(padding[..., None], 0, prediction)
            )

        if self.pooling == "first":
            return self.head(hidden[:, 0])

        if padding is None:
            pooled = (
                hidden.mean(axis=1)
                if self.pooling == "mean"
                else hidden[:, -1]
            )
        else:
            count = jnp.maximum(jnp.sum(~padding, axis=1), 1)
            if self.pooling == "mean":
                masked = jnp.where(padding[..., None], 0, hidden)
                pooled = masked.sum(axis=1) / count[:, None]
            else:
                pooled = hidden[jnp.arange(hidden.shape[0]), count - 1]

        return self.head(pooled)

    def __call__(self, data: D) -> tuple[Array]:
        """Run masked attention and return a prediction."""
        inputs = data["inputs"]
        if inputs.ndim != 3 or inputs.shape[-1] != self.input_dim:
            raise ValueError("Expected inputs shaped [batch, time, input_dim]")

        length = inputs.shape[1]
        if not 1 <= length <= self.max_length:
            raise ValueError(
                "Sequence length must be between 1 and max_length"
            )

        padding = data.get("padding_mask")
        valid_rows = None
        mask = None
        if padding is not None:
            valid_rows = _valid_padding(padding, inputs.shape[:2])
            inputs = jnp.where(padding[..., None], 0, inputs)
            mask = (~padding)[:, None, None, :]

        if self.causal:
            causal = jnp.tri(length, dtype=jnp.bool_)
            mask = causal if mask is None else mask & causal

        hidden = self.input_projection(inputs)
        if self.position_encoding is not None:
            hidden = hidden + self.position_encoding[...][:length].astype(
                hidden.dtype
            )

        hidden = self.dropout(hidden)
        for layer in self.layers:
            hidden = layer(hidden, mask)

        prediction = self._predict(self.norm(hidden), padding)
        if valid_rows is not None:
            valid_rows = valid_rows.reshape(
                (-1,) + (1,) * (prediction.ndim - 1)
            )
            prediction = jnp.where(valid_rows, prediction, jnp.nan)

        return (prediction,)
