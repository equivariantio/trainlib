"""Cross-attention masking and residual module contracts."""

import torch
import pytest

from trainlib.backends.torch.estimators.modules import CrossAttentionBlock


def test_masked_context_matches_removed_tokens():
    block = CrossAttentionBlock(8, 2).eval()
    query, context = torch.randn(2, 3, 8), torch.randn(2, 4, 8)
    expected = block(query, context)
    padded = torch.cat([context, torch.full((2, 2, 8), float("nan"))], dim=1)
    valid = torch.tensor([[True] * 4 + [False] * 2] * 2)
    torch.testing.assert_close(block(query, padded, valid), expected)
    assert expected.shape == query.shape


def test_all_absent_context_is_rejected():
    block = CrossAttentionBlock(8, 2)
    with pytest.raises(ValueError, match="valid context"):
        block(
            torch.randn(2, 3, 8),
            torch.randn(2, 4, 8),
            torch.zeros(2, 4, dtype=torch.bool),
        )


def test_gradients_reach_both_streams():
    block = CrossAttentionBlock(8, 2, dim_feedforward=12)
    query = torch.randn(2, 3, 8, requires_grad=True)
    context = torch.randn(2, 4, 8, requires_grad=True)
    block(query, context).square().mean().backward()
    assert query.grad is not None and torch.isfinite(query.grad).all()
    assert context.grad is not None and torch.isfinite(context.grad).all()
