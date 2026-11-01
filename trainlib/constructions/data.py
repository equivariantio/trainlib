"""Dataset, split, and loader construction from data configuration."""

from math import isclose, isfinite
from typing import Any

from trainlib.run import DataConfig
from trainlib.datasets import dataset_map
from trainlib.dataloaders import dataloader_map
from trainlib.construction import _prepare_component, construct_component


def prepare_data(data: DataConfig | None) -> list[str]:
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
            _prepare_component(component, dataset_map, f"dataset {name}")

        return order

    _prepare_component(data["dataset"], dataset_map, "dataset")
    if "split" not in data:
        return ["train"]

    split = data["split"]
    if not isinstance(split, dict) or split.keys() - {"fracs", "kwargs"}:
        raise ValueError("data.split must contain fracs and optional kwargs")

    fractions = split.get("fracs")
    if not isinstance(fractions, dict) or "train" not in fractions:
        raise ValueError("Split fractions must include train")

    if (
        any(
            not isinstance(name, str)
            or not name
            or type(fraction) not in {int, float}
            or not isfinite(fraction)
            or fraction < 0
            for name, fraction in fractions.items()
        )
        or fractions["train"] <= 0
        or not (
            isclose(sum(fractions.values()), 1.0)
            and sum(fractions.values()) <= 1.0
        )
    ):
        raise ValueError("Split fractions must sum to one, with train > 0")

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


def construct_data(data: DataConfig) -> tuple[Any, dict[str, Any]]:
    """Construct a training loader and named evaluation loaders.

    Accepts prepared data configuration. The caller owns seeding; evaluation
    loaders neither shuffle nor drop samples.
    """
    if "datasets" in data:
        datasets = {
            name: construct_component(
                component, dataset_map, f"dataset {name}"
            )
            for name, component in data["datasets"].items()
        }
    else:
        dataset = construct_component(data["dataset"], dataset_map, "dataset")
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

    empty = [name for name, dataset in datasets.items() if not len(dataset)]
    if empty:
        raise ValueError(f"Configured datasets must contain samples: {empty}")

    # wrap datasets with dataloaders
    loader = data["dataloader"]
    train_loader = construct_component(
        loader, dataloader_map, "dataloader", dataset=datasets["train"]
    )
    # eval dataloaders explicit avoid shuffling or dropping any samples
    eval_kwargs = {
        key: value
        for key, value in loader["kwargs"].items()
        if key not in {"sampler", "batch_sampler", "shuffle", "drop_last"}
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
        if len(data)
    }

    return train_loader, evaluation
