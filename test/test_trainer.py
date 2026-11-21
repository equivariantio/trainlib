from pathlib import Path
from collections.abc import Generator

import torch
import pytest
from torch import nn
from torch.utils.data import TensorDataset

from trainlib.trainer import Trainer
from trainlib.channels import LossChannel, RegressionChannel
from trainlib.reporter import Reporter
from trainlib.estimator import AdversarialEstimator
from trainlib.objective import SupervisedObjectiveData
from trainlib.losses.simple import SupervisedLoss
from trainlib.estimators.mlp import MLP
from trainlib.optimizers.simple import SimpleOptimizer
from trainlib.dataloaders.memory import SupervisedDataLoader
from trainlib.measures.regression import RegressionMeasure
from trainlib.optimizers.adversarial import AdversarialOptimizer


@pytest.mark.parametrize("validation_sign", [1, -1])
def test_one_sgd_step_records_measures_and_restores_best_state(
    tmp_path: Path,
    validation_sign: int,
) -> None:
    model = MLP(input_dim=1, output_dim=1, verbose=False)
    for parameter in model.parameters():
        nn.init.zeros_(parameter)
    loss = SupervisedLoss(nn.MSELoss, {})
    optimizer = SimpleOptimizer(torch.optim.SGD, {"lr": 0.1, "momentum": 0.9})
    trainer = Trainer(
        model,
        optimizer,
        loss,
        measure=RegressionMeasure(),
        measure_channel=RegressionChannel,
        device="cpu",
        reporter=Reporter(progress=False, console=False, tensorboard=False),
        chkpt_dir=tmp_path / "checkpoints",
        tblog_dir=tmp_path / "tensorboard",
    )
    inputs = torch.tensor([[-1.0], [0.0], [1.0]])
    train_loader = SupervisedDataLoader(
        TensorDataset(inputs, 2 * inputs),
        batch_size=3,
    )
    val_loader = SupervisedDataLoader(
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


def test_second_loss_term_sees_the_first_optimizer_update() -> None:
    type Batch = SupervisedObjectiveData[torch.Tensor, torch.Tensor]

    class TwoHeads(AdversarialEstimator[Batch]):
        def forward(self, data: Batch) -> tuple[torch.Tensor, ...]:
            return self.estimator_a(data)[0], self.estimator_b(data)[0]

    class StagedLoss(SupervisedLoss[Batch]):
        def __call__(self, data: Batch) -> Generator[torch.Tensor]:
            criterion = self.modules["criterion"]
            first, _ = self.estimator(data)
            yield criterion(first, data["labels"])
            first, second = self.estimator(data)
            yield criterion(second, first.detach())

    model = TwoHeads(
        MLP(input_dim=1, output_dim=1, verbose=False),
        MLP(input_dim=1, output_dim=1, verbose=False),
    )
    for parameter in model.parameters():
        nn.init.zeros_(parameter)
    optimizer = AdversarialOptimizer(
        torch.optim.SGD, torch.optim.SGD, {"lr": 0.5}, {"lr": 0.5}
    )
    trainer = Trainer(
        model,
        optimizer,
        StagedLoss(nn.MSELoss, {}),
        reporter=Reporter(progress=False, console=False, tensorboard=False),
        device="cpu",
    )
    loader = SupervisedDataLoader(
        TensorDataset(torch.zeros(1, 1), torch.ones(1, 1)), batch_size=1
    )
    trainer.train(loader, max_epochs=1, chkpt_every=2, restore_best=False)

    first, second = model(next(iter(loader)))
    torch.testing.assert_close(first, torch.ones(1, 1))
    torch.testing.assert_close(second, first)
    assert trainer.record_index.reduce(
        LossChannel, group="train", epoch=1
    ) == (0.0, 0.0)


def test_checkpoint_resume_matches_uninterrupted_updates(
    tmp_path: Path,
) -> None:
    class ScaledMSE(nn.MSELoss):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(2.0))

        def forward(
            self, inputs: torch.Tensor, labels: torch.Tensor
        ) -> torch.Tensor:
            return self.scale * super().forward(inputs, labels)

    def make_trainer() -> Trainer:
        model = MLP(input_dim=1, output_dim=1, verbose=False)
        for parameter in model.parameters():
            nn.init.zeros_(parameter)
        return Trainer(
            model,
            SimpleOptimizer(torch.optim.SGD, {"lr": 0.1, "momentum": 0.9}),
            SupervisedLoss(ScaledMSE, {}),
            reporter=Reporter(
                progress=False, console=False, tensorboard=False
            ),
            device="cpu",
            chkpt_dir=tmp_path,
        )

    inputs = torch.tensor([[-1.0], [1.0]])
    loader = SupervisedDataLoader(TensorDataset(inputs, inputs), batch_size=2)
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


@pytest.mark.parametrize("missing", ["measure", "channel"])
def test_trainer_rejects_unpaired_measure_before_binding(missing: str) -> None:
    model = MLP(input_dim=1, output_dim=1, verbose=False)
    loss = SupervisedLoss(nn.MSELoss, {})
    optimizer = SimpleOptimizer(torch.optim.SGD, {"lr": 0.1})

    channel = None if missing == "channel" else RegressionChannel
    with pytest.raises(ValueError, match="measure and measure_channel"):
        Trainer(
            model,
            optimizer,
            loss,
            device="cpu",
            measure=None if missing == "measure" else RegressionMeasure(),
            measure_channel=channel,
        )
    with pytest.raises(RuntimeError, match="Bind"):
        _ = loss.estimator
    with pytest.raises(RuntimeError, match="Bind"):
        _ = optimizer.components
