from copy import deepcopy

import torch
import pytest

from trainlib.run import Run
from trainlib.channels import RegressionChannel
from trainlib.construction import prepare_run, construct_run


@pytest.fixture
def recipe() -> Run:
    return {
        "seed": 7,
        "estimator": {
            "name": "mlp",
            "kwargs": {"input_dim": 2, "output_dim": 1, "verbose": False},
        },
        "loss": {
            "name": "supervised_loss",
            "kwargs": {"loss_comp": "mse_loss", "loss_kwargs": {}},
        },
        "optimizer": {
            "name": "simple_optimizer",
            "kwargs": {
                "optimizer_comp": "sgd",
                "optimizer_kwargs": {"lr": 0.1},
            },
        },
        "measure": {"name": "regression_measure"},
        "measure_channel": "regression_channel",
        "dataset": {
            "name": "random_xy_dataset",
            "kwargs": {"num_samples": 10, "input_dim": 2, "output_dim": 1},
        },
        "dataloader": {
            "name": "supervised_data_loader",
            "kwargs": {"batch_size": 4, "shuffle": True, "drop_last": True},
        },
        "dataset_split_fracs": {"train": 0.5, "val": 0.5},
    }


def test_prepare_run_does_not_mutate_recipe(recipe: Run) -> None:
    original = deepcopy(recipe)

    prepared = prepare_run(recipe)

    assert prepared["measure"] == {"name": "regression_measure", "kwargs": {}}
    assert prepared["restore_best"] is True
    prepared["estimator"]["kwargs"]["input_dim"] = 99
    assert recipe == original


def test_construction_seeds_fresh_objects_and_keeps_eval_tail(
    recipe: Run,
) -> None:
    prepared = prepare_run(recipe)
    first, training = construct_run(prepared)
    second, repeated_training = construct_run(prepared)

    assert first["estimator"] is not second["estimator"]
    for left, right in zip(
        first["estimator"].parameters(),
        second["estimator"].parameters(),
        strict=True,
    ):
        torch.testing.assert_close(left, right)
        assert left is not right
    assert first["measure_channel"] is RegressionChannel
    assert first["optimizer"].optimizer_comp is torch.optim.SGD
    assert isinstance(first["loss"].modules["criterion"], torch.nn.MSELoss)

    batches = list(training["val_loader"])
    assert [len(batch["inputs"]) for batch in batches] == [4, 1]
    assert sum(len(batch["inputs"]) for batch in training["train_loader"]) == 4
    for left, right in zip(batches, repeated_training["val_loader"], strict=True):
        torch.testing.assert_close(left["inputs"], right["inputs"])
        torch.testing.assert_close(left["labels"], right["labels"])


def test_prepare_run_rejects_missing_measure_channel(recipe: Run) -> None:
    del recipe["measure_channel"]

    with pytest.raises(ValueError, match="measure and measure_channel"):
        prepare_run(recipe)


def test_construction_preserves_named_auxiliary_and_final_splits(
    recipe: Run,
) -> None:
    recipe["dataset_split_fracs"] = {"train": 0.4, "val": 0.3, "test": 0.3}
    recipe["auxiliary_splits"] = ["test"]
    recipe["final_splits"] = ["val", "test"]

    _, training = construct_run(prepare_run(recipe))

    assert set(training["aux_loaders"]) == {"test"}
    assert set(training["final_loaders"]) == {"val", "test"}
    assert training["final_loaders"]["val"] is training["val_loader"]
    assert training["final_loaders"]["test"] is training["aux_loaders"]["test"]
