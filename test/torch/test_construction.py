from copy import deepcopy

import torch
import pytest

from trainlib.channels import RegressionChannel
from trainlib.runs.torch import TorchTrainRun
from trainlib.runs.train import TrainRunConfig
from trainlib.backends.torch.session import seed_session
from trainlib.backends.torch.components.loss import MSELoss


@pytest.fixture
def recipe() -> TrainRunConfig:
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
        "measures": {
            "regression_channel": {"name": "regression_measure"},
        },
        "data": {
            "dataset": {
                "name": "random_xy_dataset",
                "kwargs": {"num_samples": 10, "input_dim": 2, "output_dim": 1},
            },
            "dataloader": {
                "name": "supervised_data_loader",
                "kwargs": {
                    "batch_size": 4,
                    "shuffle": True,
                    "drop_last": True,
                },
            },
            "split": {"fracs": {"train": 0.5, "val": 0.5}},
        },
    }


def test_prepare_train_run_does_not_mutate_recipe(
    recipe: TrainRunConfig,
) -> None:
    original = deepcopy(recipe)

    prepared = TorchTrainRun(recipe).config

    assert prepared["measures"] == {
        "regression_channel": {"name": "regression_measure", "kwargs": {}},
    }
    assert prepared["restore_best"] is True
    assert prepared["data"]["split"]["kwargs"] == {}
    prepared["estimator"]["kwargs"]["input_dim"] = 99
    assert recipe == original


def test_prepare_train_run_resolves_replacements(
    recipe: TrainRunConfig,
) -> None:
    original = deepcopy(recipe)
    recipe["estimator"] = {"$replace": original["estimator"]}
    recipe["auxiliary_splits"] = {"$replace": []}
    prepared = TorchTrainRun(recipe).config
    assert prepared["estimator"] == original["estimator"]
    assert prepared["auxiliary_splits"] == []
    assert "$replace" in recipe["estimator"]


@pytest.mark.parametrize(
    ("field", "value"), [("trace_graph", True), ("tblog_dir", "logs")]
)
def test_reporter_options_require_reporter_kwargs(
    recipe: TrainRunConfig, field: str, value: bool | str
) -> None:
    with pytest.raises(ValueError, match=f"Unknown run fields:.*{field}"):
        TorchTrainRun({**recipe, field: value})

    recipe["reporter"] = {
        "name": "torch_reporter",
        "kwargs": {field: value},
    }
    prepared = TorchTrainRun(recipe).config
    assert prepared["reporter"]["kwargs"] == {field: value}


def test_explicit_caller_seeding_reproduces_construction_and_eval_tail(
    recipe: TrainRunConfig,
) -> None:
    prepared = TorchTrainRun(recipe).config
    seed_session(prepared["seed"])
    first, training = TorchTrainRun(prepared).construct()
    seed_session(prepared["seed"])
    second, repeated_training = TorchTrainRun(prepared).construct()

    assert first["estimator"] is not second["estimator"]
    for left, right in zip(
        first["estimator"].parameters(),
        second["estimator"].parameters(),
        strict=True,
    ):
        torch.testing.assert_close(left, right)
        assert left is not right
    assert tuple(first["measures"]) == (RegressionChannel,)
    assert first["optimizer"].optimizer_comp is torch.optim.SGD
    assert isinstance(first["loss"].modules["criterion"], MSELoss)

    batches = list(training["val_loader"])
    assert [len(batch["inputs"]) for batch in batches] == [4, 1]
    assert sum(len(batch["inputs"]) for batch in training["train_loader"]) == 4
    for left, right in zip(
        batches, repeated_training["val_loader"], strict=True
    ):
        torch.testing.assert_close(left["inputs"], right["inputs"])
        torch.testing.assert_close(left["labels"], right["labels"])


def test_prepare_train_run_rejects_unknown_measure_channel(
    recipe: TrainRunConfig,
) -> None:
    recipe["measures"] = {"unknown": {"name": "regression_measure"}}

    with pytest.raises(ValueError, match="Invalid measure channel name"):
        TorchTrainRun(recipe).config


def test_construction_preserves_named_auxiliary_and_final_splits(
    recipe: TrainRunConfig,
) -> None:
    recipe["data"]["split"]["fracs"] = {"train": 0.4, "val": 0.3, "test": 0.3}
    recipe["auxiliary_splits"] = ["test"]
    recipe["final_splits"] = ["val", "test"]

    _, training = TorchTrainRun(recipe).construct()

    assert set(training["aux_loaders"]) == {"test"}
    assert set(training["final_loaders"]) == {"val", "test"}
    assert training["final_loaders"]["val"] is training["val_loader"]
    assert training["final_loaders"]["test"] is training["aux_loaders"]["test"]


@pytest.mark.parametrize("named", [False, True])
def test_as_is_datasets_never_split(
    recipe: TrainRunConfig,
    monkeypatch: pytest.MonkeyPatch,
    named: bool,
) -> None:
    from trainlib.backends.torch.dataset import TorchRandomXYDataset

    def unexpected_split(*args: object, **kwargs: object) -> None:
        raise AssertionError("As-is dataset must not be split")

    monkeypatch.setattr(TorchRandomXYDataset, "split", unexpected_split)
    data = recipe["data"]
    del data["split"]
    data["dataloader"]["kwargs"].update(shuffle=False, drop_last=False)
    if named:
        source = data.pop("dataset")
        heldout = deepcopy(source)
        heldout["kwargs"]["num_samples"] = 3
        data["datasets"] = {"test": heldout, "train": source}
    _, training = TorchTrainRun(recipe).construct()
    train_batches = list(training["train_loader"])
    final_batches = list(training["final_loaders"]["train"])
    assert sum(len(batch["inputs"]) for batch in train_batches) == 10
    for train, final in zip(train_batches, final_batches, strict=True):
        torch.testing.assert_close(train["inputs"], final["inputs"])
        torch.testing.assert_close(train["labels"], final["labels"])
    assert training["val_loader"] is None
    if named:
        assert (
            sum(
                len(batch["inputs"])
                for batch in training["final_loaders"]["test"]
            )
            == 3
        )


@pytest.mark.parametrize(
    "problem",
    ["both", "neither", "named_split", "unknown_final", "override_fracs"],
)
def test_invalid_data_modes_are_rejected(recipe, problem):
    data = recipe["data"]
    if problem == "both":
        data["datasets"] = {"train": deepcopy(data["dataset"])}
    elif problem == "neither":
        del data["dataset"]
    elif problem == "named_split":
        data["datasets"] = {"train": data.pop("dataset")}
    elif problem == "unknown_final":
        recipe["final_splits"] = ["absent"]
    else:
        data["split"]["kwargs"] = {"fracs": [1.0]}
    with pytest.raises(ValueError):
        TorchTrainRun(recipe).config


def test_named_dataset_order_is_canonical(recipe):
    source = recipe["data"].pop("dataset")
    del recipe["data"]["split"]
    recipe["data"]["datasets"] = {
        name: deepcopy(source) for name in ("test", "val", "train")
    }
    prepared = TorchTrainRun(recipe).config
    assert list(prepared["data"]["datasets"]) == ["train", "val", "test"]
    assert prepared["final_splits"] == ["train", "val", "test"]


def test_environment_dataset_selection_preserves_original_view(
    recipe, monkeypatch
):
    from domainlib.environment import Environment
    from domainlib.environments import environment_map

    from trainlib.backends.torch.dataset import TorchRandomXYDataset

    class Setting(Environment):
        def __init__(self):
            self.datasets = {"observed": TorchRandomXYDataset(20, 2, 1)}

    monkeypatch.setitem(environment_map, "test_setting", Setting)
    recipe["environment"] = {"name": "test_setting"}
    recipe["observations"] = {"dataset": "observed", "num_samples": 10}
    run = TorchTrainRun(recipe)
    env = Setting()
    original = env.datasets["observed"]
    # Selection is positional within an existing view, not base-domain indices.
    original.indices = list(range(5, 20))
    _, first = run.construct(environment=env)
    _, second = run.construct(environment=env)
    assert original.indices == list(range(5, 20))
    assert len(original) == 15
    assert (
        first["train_loader"].dataset.indices
        == second["train_loader"].dataset.indices
    )
    assert len(first["train_loader"].dataset) == 5
