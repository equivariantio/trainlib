"""Reusable attention modules."""

import torch
from torch import nn, Tensor


class CrossAttentionBlock(nn.Module):
    """Pre-LN cross attention with a token-wise fully connected net.

    - inputs have batch shapes [batch, tokens, width]
    - query/context lengths may differ
    - output shape matches the query shape
    - query and context vectors share width dimension

    Note that no positional encoding or causal mask is applied and fully absent
    rows are explicitly rejected (rather than implicitly performing an
    all-masked softmax).
    """

    def __init__(
        self,
        width: int,
        heads: int,
        *,
        dim_feedforward: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if width < 1 or heads < 1 or width % heads:
            raise ValueError("width must be positive and divisible by heads.")

        hidden_dim = 4 * width if dim_feedforward is None else dim_feedforward
        if hidden_dim < 1 or not 0 <= dropout < 1:
            raise ValueError(
                "Require positive dim_feedforward and dropout in [0, 1)"
            )

        self.width = width
        self.residual_dropout = nn.Dropout(dropout)
        self.query_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(
            width, heads, batch_first=True, dropout=dropout
        )
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, width),
        )

    def forward(
        self, query: Tensor, context: Tensor, valid: Tensor | None = None
    ) -> Tensor:
        message = "Expected query/context [batch, tokens, width]"
        if query.ndim != 3 or context.ndim != 3:
            raise ValueError(message)
        if query.shape[0] != context.shape[0]:
            raise ValueError(message)
        if query.shape[-1] != self.width or context.shape[-1] != self.width:
            raise ValueError(message)

        if context.shape[1] == 0:
            raise ValueError("Cross attention requires nonempty context")

        if valid is not None:
            if valid.device != context.device:
                raise ValueError("Context and validity must share a device")
            if valid.dtype != torch.bool or valid.shape != context.shape[:2]:
                raise ValueError("Context validity shape/dtype mismatch.")
            if not valid.any(dim=1).all():
                raise ValueError(
                    "Cross attention needs >=1 valid context token per row."
                )

            context = torch.where(
                valid[..., None], context, torch.zeros_like(context)
            )

        memory = self.context_norm(context)
        message, _ = self.attention(
            self.query_norm(query),
            memory,
            memory,
            key_padding_mask=None if valid is None else ~valid,
            need_weights=False,
        )
        hidden = query + self.residual_dropout(message)

        return hidden + self.residual_dropout(self.ffn(self.ffn_norm(hidden)))
