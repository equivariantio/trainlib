"""Dataset, split, and loader construction from data configuration."""

from copy import copy
from math import isclose, isfinite
from random import Random
from collections.abc import Mapping, Callable, Collection

from domainlib.dataset import BatchedDataset
from domainlib.environment import Environment

from trainlib.run import Component, DataConfig
from trainlib.dataloader import DataLoader
from trainlib.construction import _prepare_component, construct_component


def prepare_data(
    data: DataConfig | None,
    *,
    dataset_map: Mapping[str, Callable[..., BatchedDataset]],
    dataloader_map: Mapping[str, Callable[..., DataLoader]],
) -> list[str]:
    """Validate and prepare data-specific config.

    This is factored out due to the marginally more involved composite data
    piece of the config. All other items are mostly plainly specified directly
    with their expected constructor args, but we also want to handle actions
    *outside* the constructor scope for datasets/dataloaders (like splitting).
    """
    if (
        not isinstance(data, dict)
        or data.keys() - DataConfig.__annotations__.keys()
    ):
        raise ValueError(
            "data must contain dataset or datasets, splits, and dataloader"
        )

    if ("dataset" in data) == ("datasets" in data):
        raise ValueError(
            "Provide exactly one of data.dataset or data.datasets"
        )

    _prepare_component(data.get("dataloader"), dataloader_map, "dataloader")

    if "datasets" in data:
        if "split" in data:
            raise ValueError("data.split cannot accompany named datasets")

        named = data["datasets"]
        if (
            not isinstance(named, dict)
            or "train" not in named
            or any(not isinstance(name, str) or not name for name in named)
        ):
            raise ValueError(
                "data.datasets must map nonempty names and include train"
            )

        # stable order keeps seeded construction independent of JSON key order
        order = [
            name
            for name in (
                "train",
                "val",
                *sorted(named.keys() - {"train", "val"}),
            )
            if name in named
        ]

        data["datasets"] = {name: named[name] for name in order}
        for name, component in data["datasets"].items():
            if not isinstance(component, str):
                _prepare_component(component, dataset_map, f"dataset {name}")
            elif not component:
                raise ValueError("Environment dataset names must be nonempty")

        return order

    if not isinstance(data["dataset"], str):
        _prepare_component(data["dataset"], dataset_map, "dataset")
    elif not data["dataset"]:
        raise ValueError("Environment dataset names must be nonempty")
    if "split" not in data:
        return ["train"]

    split = data["split"]
    if not isinstance(split, dict) or split.keys() - {"fracs", "kwargs"}:
        raise ValueError("data.split must contain fracs and optional kwargs")

    fractions = split.get("fracs")
    if not isinstance(fractions, dict) or "train" not in fractions:
        raise ValueError("Split fractions must include train")

    message = "Split fractions must sum to one, with train > 0"
    for name, fraction in fractions.items():
        if not isinstance(name, str) or not name:
            raise ValueError(message)

        if (
            type(fraction) not in {int, float}
            or not isfinite(fraction)
            or fraction < 0
        ):
            raise ValueError(message)

    total = sum(fractions.values())
    if fractions["train"] <= 0 or not isclose(total, 1.0) or total > 1.0:
        raise ValueError(message)

    split.setdefault("kwargs", {})
    if {"fracs", "dataset"}.intersection(split["kwargs"]):
        raise ValueError("Split kwargs cannot override fracs or dataset")

    split["fracs"] = {
        name: fractions[name]
        for name in (
            "train",
            "val",
            *sorted(fractions.keys() - {"train", "val"}),
        )
        if name in fractions
    }

    return [name for name, fraction in split["fracs"].items() if fraction > 0]


def construct_data(
    data: DataConfig,
    *,
    dataset_map: Mapping[str, Callable[..., BatchedDataset]],
    dataloader_map: Mapping[str, Callable[..., DataLoader]],
    evaluation_exclude: Collection[str] = (),
    environment: Environment | None = None,
    num_samples: int | None = None,
    seed: int = 0,
) -> tuple[DataLoader, dict[str, DataLoader]]:
    """Construct a training loader and named evaluation loaders.

    Accepts prepared data configuration. The caller owns seeding; evaluation
    loaders neither shuffle nor drop samples.
    """

    def dataset_from(component: Component | str) -> BatchedDataset:
        if isinstance(component, str):
            if environment is None:
                raise ValueError(
                    "Named dataset selection requires an environment"
                )
            return environment.datasets[component]
        return construct_component(component, dataset_map, "dataset")

    if "datasets" in data:
        if num_samples is not None:
            raise ValueError(
                "num_samples requires one dataset before splitting"
            )
        datasets = {
            name: dataset_from(component)
            for name, component in data["datasets"].items()
        }
    else:
        dataset = dataset_from(data["dataset"])
        if num_samples is not None:
            if type(num_samples) is not int or not 0 < num_samples <= len(
                dataset
            ):
                raise ValueError(
                    "num_samples must be positive and fit the dataset"
                )

            dataset = copy(dataset)
            dataset.indices = Random(seed).sample(
                range(len(dataset)), num_samples
            )

        if "split" in data:
            split = data["split"]
            fractions = split["fracs"]
            pieces = dataset.split(
                fracs=list(fractions.values()), **split["kwargs"]
            )
            datasets = {
                name: piece
                for (name, fraction), piece in zip(
                    fractions.items(), pieces, strict=True
                )
                if fraction > 0
            }
        else:
            datasets = {"train": dataset}

    return construct_loaders(
        data["dataloader"],
        datasets,
        dataloader_map=dataloader_map,
        evaluation_exclude=evaluation_exclude,
    )


def construct_loaders(
    loader: Component,
    datasets: Mapping[str, BatchedDataset],
    *,
    dataloader_map: Mapping[str, Callable[..., DataLoader]],
    evaluation_exclude: Collection[str] = (),
) -> tuple[DataLoader, dict[str, DataLoader]]:
    """Wrap prepared datasets with training and complete evaluation loaders."""
    empty = [name for name, dataset in datasets.items() if not len(dataset)]
    if empty:
        raise ValueError(f"Configured datasets must contain samples: {empty}")

    # wrap datasets with dataloaders
    train_loader = construct_component(
        loader, dataloader_map, "dataloader", dataset=datasets["train"]
    )

    # eval dataloaders explicitly avoid shuffling or dropping any samples
    eval_kwargs = {
        key: value
        for key, value in loader["kwargs"].items()
        if key not in evaluation_exclude
    }
    eval_kwargs.update(shuffle=False, drop_last=False)

    evaluation = {
        name: construct_component(
            {"name": loader["name"], "kwargs": eval_kwargs},
            dataloader_map,
            "dataloader",
            dataset=data,
        )
        for name, data in datasets.items()
    }

    return train_loader, evaluation
