from pathlib import Path

import torch
import pytest
from torch import nn
from torch.utils.data import TensorDataset

from trainlib.channels import LossChannel, RegressionChannel
from trainlib.reporter import Reporter
from trainlib.backends.torch.measure import TorchRegressionMeasure
from trainlib.backends.torch.trainer import TorchTrainer
from trainlib.backends.torch.losses.simple import SupervisedTorchLoss
from trainlib.backends.torch.estimators.mlp import MLP
from trainlib.backends.torch.components.loss import MSELoss
from trainlib.backends.torch.optimizers.simple import SimpleTorchOptimizer
from trainlib.backends.torch.dataloaders.memory import (
    SupervisedTorchDataLoader,
)


@pytest.mark.parametrize("validation_sign", [1, -1])
def test_one_sgd_step_records_measures_and_restores_best_state(
    tmp_path: Path,
    validation_sign: int,
) -> None:
    model = MLP(input_dim=1, output_dim=1, verbose=False)
    for parameter in model.parameters():
        nn.init.zeros_(parameter)
    loss = SupervisedTorchLoss(MSELoss, {})
    optimizer = SimpleTorchOptimizer(
        torch.optim.SGD, {"lr": 0.1, "momentum": 0.9}
    )
    trainer = TorchTrainer(
        model,
        optimizer,
        loss,
        measures={RegressionChannel: TorchRegressionMeasure()},
        device="cpu",
        reporter=Reporter(progress=False, console=False),
        chkpt_dir=tmp_path / "checkpoints",
    )
    inputs = torch.tensor([[-1.0], [0.0], [1.0]])
    train_loader = SupervisedTorchDataLoader(
        TensorDataset(inputs, 2 * inputs),
        batch_size=3,
    )
    val_loader = SupervisedTorchDataLoader(
        TensorDataset(inputs, validation_sign * 2 * inputs),
        batch_size=2,
    )

    result = trainer.train(
        train_loader,
        val_loader,
        max_epochs=1,
        chkpt_every=2,
        session_name="test",
        restore_best=True,
        final_loaders={"held_out": val_loader},
    )

    assert result is model
    records = trainer.record_index.select(session="test", group="val")
    initial_loss = records.reduce(LossChannel, epoch=0)[0]
    assert initial_loss == pytest.approx(8 / 3)
    final_mse = (validation_sign * 2 - 4 / 15) ** 2 * 2 / 3
    recorded_loss = records.reduce(LossChannel, epoch=1)[0]
    recorded_mse = records.reduce(RegressionChannel, epoch=1)["mse"]
    assert recorded_loss == pytest.approx(final_mse)
    assert recorded_mse == pytest.approx(final_mse)
    assert len(records.values(RegressionChannel, epoch=1)) == 2

    # Opposing validation labels select epoch zero, including optimizer state.
    expected_weight = 4 / 15 if validation_sign == 1 else 0.0
    torch.testing.assert_close(
        model({"inputs": inputs})[0],
        inputs * expected_weight,
    )
    assert bool(optimizer.components[0].state) == (validation_sign == 1)
    assert not (tmp_path / "tensorboard").exists()

    final = trainer.record_index.select(session="final", group="held_out")
    selected_epoch = 1 if validation_sign == 1 else 0
    assert {record.epoch for record in final} == {selected_epoch}
    selected_mse = (validation_sign * 2 - expected_weight) ** 2 * 2 / 3
    assert final.reduce(LossChannel)[0] == pytest.approx(selected_mse)
    final_mse = final.reduce(RegressionChannel)["mse"]
    assert final_mse == pytest.approx(selected_mse)


def test_checkpoint_resume_matches_uninterrupted_updates(
    tmp_path: Path,
) -> None:
    class ScaledMSE(MSELoss):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(2.0))

        def forward(
            self, inputs: torch.Tensor, labels: torch.Tensor
        ) -> torch.Tensor:
            return self.scale * super().forward(inputs, labels)

    def make_trainer() -> TorchTrainer:
        model = MLP(input_dim=1, output_dim=1, verbose=False)
        for parameter in model.parameters():
            nn.init.zeros_(parameter)
        return TorchTrainer(
            model,
            SimpleTorchOptimizer(
                torch.optim.SGD, {"lr": 0.1, "momentum": 0.9}
            ),
            SupervisedTorchLoss(ScaledMSE, {}),
            reporter=Reporter(progress=False, console=False),
            device="cpu",
            chkpt_dir=tmp_path,
        )

    inputs = torch.tensor([[-1.0], [1.0]])
    loader = SupervisedTorchDataLoader(
        TensorDataset(inputs, inputs), batch_size=2
    )
    original = make_trainer()
    original.train(
        loader,
        max_epochs=2,
        chkpt_every=1,
        restore_best=False,
        session_name="original",
    )

    resumed = make_trainer()
    resumed.load_state(tmp_path / "original", epoch=1)
    assert len(resumed.record_index) == 0
    assert resumed.loss.modules["criterion"].scale.item() == pytest.approx(1.9)

    resumed.train(
        loader, max_epochs=2, restore_best=False, session_name="resumed"
    )
    batch = next(iter(loader))
    torch.testing.assert_close(
        resumed.estimator(batch), original.estimator(batch)
    )
    torch.testing.assert_close(
        resumed.loss.modules["criterion"].scale,
        original.loss.modules["criterion"].scale,
    )
    assert {record.epoch for record in resumed.record_index} == {1, 2}
