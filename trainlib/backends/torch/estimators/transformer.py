"""Transformer encoder for fixed-length sequence regression."""

import math
from typing import Literal

import torch
from torch import nn, Tensor

from trainlib.estimators.sequence import (
    SequenceObjectiveData as BaseSequenceObjectiveData,
)
from trainlib.backends.torch.estimator import SupervisedTorchEstimator


class SequenceObjectiveData(BaseSequenceObjectiveData[Tensor]):
    """Sequence forecasting objective with optional right-padding mask."""


class SequenceTransformer[D: SequenceObjectiveData](
    SupervisedTorchEstimator[D]
):
    """Encode observed tokens and regress from the last encoded position.

    - Inputs shape: [batch, time, input_dim]
    - Return prediction shape:[batch, output_dim]

    All input positions are observed context, so attention is bidirectional
    within that context unless ``causal=True`` is set. ``pooling`` selects
    last/first/mean sequence readout or ``none`` for [batch, time, output_dim]
    predictions. Optional boolean ``padding_mask`` has shape [batch, time],
    with True for right-padding. Each row is expected to have at least one
    valid token. Token-wise padded outputs are zeroed, but their exclusion from
    the loss remains the responsibility of the objective.

    Note that the linear output head produces unconstrained values (or
    classification logits), with loss specifics relegated to pipeline
    specification in the ``Trainer`` as usual. This class also just defines an
    encoder and doesn't handle any autoregressive generation or encoder-decoder
    setup.
    """

    position_encoding: Tensor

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
    ) -> None:
        super().__init__()

        dimensions = (
            input_dim,
            output_dim,
            d_model,
            nhead,
            num_layers,
            dim_feedforward,
            max_length,
        )
        if any(value < 1 for value in dimensions):
            raise ValueError("Model dimensions/layer counts must be positive")
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        if pooling not in {"last", "first", "mean", "none"}:
            raise ValueError("pooling must be last, first, mean, or none")
        if activation not in {"relu", "gelu"}:
            raise ValueError("activation must be relu or gelu")

        self.pooling = pooling
        self.causal = causal
        self.positional_encoding = positional_encoding
        self.input_dim = input_dim
        self.max_length = max_length
        self.input_projection = nn.Linear(input_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

        for block in self.encoder.layers:
            for parameter in block.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
        self.head = nn.Linear(d_model, output_dim)

        positions = torch.arange(max_length, dtype=torch.float32)[:, None]
        frequencies = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        encoding = torch.zeros(max_length, d_model)
        encoding[:, 0::2] = torch.sin(positions * frequencies)
        encoding[:, 1::2] = torch.cos(positions * frequencies[: d_model // 2])
        self.register_buffer("position_encoding", encoding[None])

    def forward(self, data: D) -> tuple[Tensor, ...]:
        inputs = data["inputs"]
        if inputs.ndim != 3 or inputs.shape[-1] != self.input_dim:
            raise ValueError("Expected inputs shaped [batch, time, input_dim]")

        length = inputs.shape[1]
        if not 1 <= length <= self.max_length:
            raise ValueError(
                "Sequence length must be between 1 and max_length"
            )

        padding = data.get("padding_mask")
        if padding is not None:
            if (
                padding.dtype != torch.bool
                or padding.shape != inputs.shape[:2]
            ):
                raise ValueError("padding_mask must be boolean [batch, time]")
            if padding.device != inputs.device:
                raise ValueError("padding_mask and inputs must share a device")
            if (
                padding[:, 0].any()
                or (padding[:, :-1] & ~padding[:, 1:]).any()
            ):
                raise ValueError("Require nonempty sequences w/ right-padding")

            inputs = inputs.masked_fill(padding.unsqueeze(-1), 0)

        hidden = self.input_projection(inputs)
        if self.positional_encoding:
            hidden = hidden + self.position_encoding[:, :length].to(
                hidden.dtype
            )

        mask = None
        if self.causal:
            mask = torch.ones(
                length, length, device=inputs.device, dtype=torch.bool
            ).triu(1)

        hidden = self.encoder(
            self.dropout(hidden), mask=mask, src_key_padding_mask=padding
        )

        # TODO: fix this ugly conditional
        if self.pooling == "none":
            prediction = self.head(hidden)
            if padding is not None:
                prediction = prediction.masked_fill(padding.unsqueeze(-1), 0)
            return (prediction,)
        if self.pooling == "first":
            pooled = hidden[:, 0]
        elif self.pooling == "mean":
            if padding is None:
                pooled = hidden.mean(dim=1)
            else:
                pooled = hidden.masked_fill(padding.unsqueeze(-1), 0).sum(
                    dim=1
                )
                pooled = pooled / (~padding).sum(dim=1, keepdim=True)
        else:
            if padding is None:
                pooled = hidden[:, -1]
            else:
                last = (~padding).sum(dim=1) - 1
                pooled = hidden[
                    torch.arange(inputs.shape[0], device=inputs.device), last
                ]

        return (self.head(pooled),)
