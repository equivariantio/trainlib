"""
Shared construction of run components from registered configuration objects
"""

import json
from math import isclose, isfinite
from typing import Any
from collections.abc import Mapping

from trainlib.run import TrainRun, Component, DataConfig
from trainlib.losses import loss_map
from trainlib.channels import channel_map
from trainlib.datasets import dataset_map
from trainlib.measures import measure_map
from trainlib.reporters import reporter_map
from trainlib.estimators import estimator_map
from trainlib.optimizers import optimizer_map
from trainlib.dataloaders import dataloader_map
from trainlib.utils.session import seed_all_backends
from trainlib.utils.config import merge_config
from trainlib.components.loss import loss_comp_map
from trainlib.components.optimizer import optimizer_comp_map


def get_cls_from_map(
    object_map: Mapping[str, type[Any]],
    object_name: str,
    object_str: str,
) -> type[Any]:
    """
    Look up a registered class and report issues on key failures.
    """

    try:
        return object_map[object_name]
    except KeyError as error:
        raise ValueError(
            f"Invalid {object_str} name '{object_name}', "
            f"must be one of {list(object_map)}"
        ) from error


def resolve_components(
    value: Any,
    component_map: Mapping[str, type[Any]],
    component_kind: str,
) -> Any:
    """
    Replace recognized config strings recursively with component classes.

    This method vastly simplifies construction when we need to refer to many
    object names in a nested config, at the risk of possibly clashing arguments
    with component names. The provided component map should therefore be chosen
    selectively so as to only yield object references that are expected of
    possible ``value`` contents. Strings and values that don't match registry
    items are left as they are.
    """

    if isinstance(value, str) and value in component_map:
        return get_cls_from_map(component_map, value, component_kind)

    if isinstance(value, Mapping):
        return {
            key: resolve_components(item, component_map, component_kind)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return type(value)(
            resolve_components(item, component_map, component_kind)
            for item in value
        )

    return value


def _prepare_component(
    description: Any,
    registry: Mapping[str, type[Any]],
    kind: str,
) -> None:
    """
    Validate and prepare a component config and fill its optional kwargs.
    """

    if not isinstance(description, dict) or not isinstance(
        description.get("name"), str
    ):
        raise ValueError(f"TrainRun requires a named {kind} description")

    if description.keys() - {"name", "kwargs"}:
        raise ValueError(f"Unknown {kind} description fields")

    description.setdefault("kwargs", {})
    if not isinstance(description["kwargs"], dict):
        raise ValueError(f"{kind} kwargs must be a mapping")

    get_cls_from_map(registry, description["name"], kind)


def _prepare_data(data: DataConfig | None) -> list[str]:
    """
    Validate and prepare data-specific config.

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


def prepare_train_run(run: TrainRun) -> TrainRun:
    """
    Fill and check a complete run config object.

    The provided ``TrainRun`` instance should include all desired components for the
    run instance in question. This function then extends that object with
    default settings and performs consistency checks on key attributes.
    """

    run = merge_config({}, run)
    if not isinstance(run, dict):
        raise ValueError("TrainRun must resolve to a mapping")
    unknown = run.keys() - TrainRun.__annotations__.keys()
    if unknown:
        raise ValueError(f"Unknown run fields: {sorted(unknown)}")

    values: TrainRun = {
        "name": "run",
        "seed": 0,
        "val_loss": None,
        "measure": None,
        "measure_channel": None,
        "reporter": {"name": "reporter", "kwargs": {}},
        "auxiliary_splits": [],
        "device": "cpu",
        "chkpt_dir": "chkpt/",
        "tblog_dir": "tblog/",
        "trace_graph": False,
        "max_epochs": 10,
        "stop_after_epochs": 5,
        "summarize_every": 1,
        "chkpt_every": 1,
        "session_name": "train",
        "restore_best": True,
        **run,
    }

    try:
        values = json.loads(json.dumps(values, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(
            "TrainRun fields must be JSON-compatible descriptions"
        ) from error

    if not isinstance(values["name"], str) or not values["name"]:
        raise ValueError("TrainRun name must be non-empty")
    if "group" in values and (
        not isinstance(values["group"], str) or not values["group"]
    ):
        raise ValueError("TrainRun group label must be non-empty")

    seed = values["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32)")

    if not isinstance(values["device"], str) or not values["device"]:
        raise ValueError("Device must be a non-empty string")

    measure_channel = values["measure_channel"]
    if (values["measure"] is None) != (measure_channel is None):
        raise ValueError("Provide measure and measure_channel together")
    if measure_channel is not None:
        if not isinstance(measure_channel, str):
            raise ValueError(
                "measure_channel must name a registered Channel class"
            )
        get_cls_from_map(channel_map, measure_channel, "measure channel")

    registries = {
        "estimator": estimator_map,
        "optimizer": optimizer_map,
        "loss": loss_map,
        "val_loss": loss_map,
        "measure": measure_map,
        "reporter": reporter_map,
    }
    for field, registry in registries.items():
        description = values.get(field)
        if description is None and field in {"val_loss", "measure"}:
            continue

        _prepare_component(description, registry, field)

    available = _prepare_data(values.get("data"))
    values.setdefault("final_splits", available)
    for field in ("auxiliary_splits", "final_splits"):
        names = values[field]
        if (
            not isinstance(names, list)
            or any(
                not isinstance(name, str)
                or name not in available
                or (field == "auxiliary_splits" and name in {"train", "val"})
                for name in names
            )
            or len(names) != len(set(names))
        ):
            raise ValueError(
                f"{field} must name distinct available datasets; "
                "auxiliary_splits excludes train and val"
            )

    return values


def construct_component(
    component: Component,
    registry: Mapping[str, type[Any]],
    kind: str,
    component_map: Mapping[str, type[Any]] | None = None,
    **extra: Any,
) -> Any:
    """
    Instantiate a registered component with optional dependencies.
    """

    cls = get_cls_from_map(registry, component["name"], kind)
    kwargs = component.get("kwargs", {})
    if component_map is not None:
        kwargs = resolve_components(kwargs, component_map, kind)

    return cls(**{**kwargs, **extra})


def construct_train_run(
    run: TrainRun,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Construct Trainer/train arguments, including named evaluation loaders.

    The expected input is a complete run output from a call to ``prepare_train_run``,
    which produces a self-consistent, ready-to-go TrainRun config (which is
    serializable). This function *builds* the actual component objects using
    using that prepared spec, and readies them in the form expected by
    ``Trainer`` construction (the ``trainer_args``) and by the loop
    ``Trainer.train(...)`` (the ``train_args``).
    """

    # apply seed prior to any initialization
    seed_all_backends(run["seed"])

    # configure dataset splits and train/val/aux sets
    data = run["data"]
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

    # build core train flow objects (model and optimizer/loss strategies)
    estimator = construct_component(
        run["estimator"], estimator_map, "estimator"
    )
    optimizer = construct_component(
        run["optimizer"], optimizer_map, "optimizer", optimizer_comp_map
    )
    loss = construct_component(run["loss"], loss_map, "loss", loss_comp_map)
    val_loss = (
        construct_component(
            run["val_loss"], loss_map, "validation loss", loss_comp_map
        )
        if run["val_loss"] is not None
        else None
    )

    # construct additional model measurement and reporting equipment
    measure = (
        construct_component(run["measure"], measure_map, "measure")
        if run["measure"] is not None
        else None
    )
    measure_channel = (
        get_cls_from_map(
            channel_map, run["measure_channel"], "measure channel"
        )
        if run["measure_channel"] is not None
        else None
    )
    reporter = construct_component(
        run["reporter"],
        reporter_map,
        "reporter",
        tblog_dir=run["tblog_dir"],
        trace_graph=run["trace_graph"],
    )

    trainer_args = {
        "estimator": estimator,
        "optimizer": optimizer,
        "loss": loss,
        "val_loss": val_loss,
        "measure": measure,
        "measure_channel": measure_channel,
        "reporter": reporter,
        "device": run["device"],
        "chkpt_dir": run["chkpt_dir"],
        "tblog_dir": run["tblog_dir"],
        "trace_graph": run["trace_graph"],
    }
    train_args = {
        "train_loader": train_loader,
        "val_loader": evaluation.get("val"),
        "aux_loaders": {
            name: evaluation[name] for name in run["auxiliary_splits"]
        },
        "final_loaders": {
            name: evaluation[name] for name in run["final_splits"]
        },
        **{
            key: run[key]
            for key in (
                "max_epochs",
                "stop_after_epochs",
                "summarize_every",
                "chkpt_every",
                "session_name",
                "restore_best",
            )
        },
    }

    return trainer_args, train_args
