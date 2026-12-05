import torch
import pytest

from trainlib.construction import construct_component
from trainlib.backends.torch.estimators import estimator_map


@pytest.mark.parametrize(
    "name, options, shape, auxiliary_width",
    [
        ("lstm", {"hidden_dim": 4, "bidirectional": True}, (3, 2), None),
        ("multihead_lstm", {"hidden_dim": 4, "head_dims": [1, 2]}, (3, 2), 3),
        ("multihead_lstm", {"hidden_dim": 4}, (3, 2), 0),
        (
            "conv_gru",
            {"gru_dim": 4, "conv_dim": 3, "temporal_dim": 5},
            (3, 2, 1),
            None,
        ),
    ],
    ids=["bidirectional", "two-heads", "default-heads", "convolutional"],
)
def test_recurrent_estimators_accept_channel_first_batches(
    name: str,
    options: dict[str, object],
    shape: tuple[int, ...],
    auxiliary_width: int | None,
) -> None:
    model = construct_component(
        {
            "name": name,
            "kwargs": {
                "input_dim": 2,
                "output_dim": 2,
                "num_layers": 1,
                "verbose": False,
                **options,
            },
        },
        estimator_map,
        "estimator",
    )
    inputs = torch.linspace(-0.75, 0.75, 30).reshape(3, 2, 5).requires_grad_()
    prediction, *auxiliary = model({"inputs": inputs})

    assert prediction.shape == shape
    if auxiliary_width is not None:
        (head_predictions,) = auxiliary
        assert head_predictions.shape == (3, auxiliary_width)

    prediction.square().mean().backward()
    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    assert torch.count_nonzero(inputs.grad)
