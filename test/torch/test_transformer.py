"""Sequence transformer readout and attention behavior."""

import torch
import pytest

from trainlib.backends.torch.estimators import (
    estimator_map,
    SequenceTransformer,
)


def model(**kwargs):
    return SequenceTransformer(
        input_dim=3,
        output_dim=2,
        d_model=8,
        nhead=2,
        num_layers=2,
        dropout=0,
        **kwargs,
    ).eval()


def test_registered():
    assert estimator_map["sequence_transformer"] is SequenceTransformer


@pytest.mark.parametrize("pooling", ["last", "first", "mean", "none"])
def test_padding_matches_unpadded_sequence(pooling):
    estimator = model(pooling=pooling)
    inputs = torch.randn(1, 4, 3)
    padded = torch.cat((inputs, torch.full((1, 3, 3), float("nan"))), dim=1)
    (expected,) = estimator({"inputs": inputs})
    (actual,) = estimator(
        {
            "inputs": padded,
            "padding_mask": torch.tensor([[False] * 4 + [True] * 3]),
        }
    )
    if pooling == "none":
        assert torch.count_nonzero(actual[:, 4:]) == 0
        actual = actual[:, :4]
    torch.testing.assert_close(actual, expected)


def test_causal_tokens_ignore_future_inputs():
    estimator = model(pooling="none", causal=True)
    inputs = torch.randn(2, 8, 3)
    changed = inputs.clone()
    changed[:, 4:] += 10
    (before,) = estimator({"inputs": inputs})
    (after,) = estimator({"inputs": changed})
    torch.testing.assert_close(before[:, :4], after[:, :4])


def test_rejects_empty_or_interior_padding():
    estimator = model()
    for mask in [[True, True, True], [False, True, False]]:
        with pytest.raises(ValueError, match="right-padding"):
            estimator(
                {
                    "inputs": torch.randn(1, 3, 3),
                    "padding_mask": torch.tensor([mask]),
                }
            )
