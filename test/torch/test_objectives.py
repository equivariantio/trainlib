import torch
import pytest
from torch import nn

from trainlib.backends.torch.losses.simple import SupervisedTorchLoss
from trainlib.backends.torch.estimators.mlp import MLP
from trainlib.backends.torch.components.loss import MSELoss
from trainlib.backends.torch.optimizers.simple import SimpleTorchOptimizer


@pytest.mark.parametrize(
    "reduction, expected_loss",
    [("mean", 7.5), ("sum", 30.0)],
)
def test_supervised_loss_reports_same_mean_for_both_reductions(
    reduction: str,
    expected_loss: float,
) -> None:
    model = MLP(input_dim=1, output_dim=2, verbose=False)
    for parameter in model.parameters():
        nn.init.zeros_(parameter)

    loss = SupervisedTorchLoss(MSELoss, {"reduction": reduction})
    batch = {
        "inputs": torch.ones(2, 1),
        "labels": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
    }
    (value,) = loss.term(batch, model)

    assert value.item() == pytest.approx(expected_loss)
    assert value.requires_grad
    assert loss.reporting_statistics(batch, value, 0) == (30.0, 4.0)


def test_optimizer_binding_deduplicates_model_and_loss_parameters() -> None:
    model = MLP(input_dim=1, output_dim=1, verbose=False)
    loss = SupervisedTorchLoss(MSELoss, {})

    # loss flows may own trainable state and share parameters with its model
    loss.modules.register_parameter("scale", nn.Parameter(torch.ones(())))
    loss.modules.register_parameter("shared", next(model.parameters()))

    optimizer = SimpleTorchOptimizer(torch.optim.SGD, {"lr": 0.1})
    optimizer.bind(model, loss)
    (component,) = optimizer.components

    parameters = [
        p for group in component.param_groups for p in group["params"]
    ]
    expected = {id(p) for p in model.parameters()} | {id(loss.modules.scale)}

    assert len(parameters) == len(expected)
    assert {id(p) for p in parameters} == expected
    assert optimizer.bind(model, loss).components[0] is component

    with pytest.raises(ValueError, match="different estimator/loss"):
        optimizer.bind(model, SupervisedTorchLoss(MSELoss, {}))
