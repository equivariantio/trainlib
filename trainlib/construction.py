"""
Shared construction of run components from registered configuration objects
"""

import json
from math import isclose, isfinite
from typing import Any
from collections.abc import Mapping

from trainlib.run import Run, Component
from trainlib.losses import loss_map
from trainlib.channels import channel_map
from trainlib.datasets import dataset_map
from trainlib.measures import measure_map
from trainlib.reporters import reporter_map
from trainlib.estimators import estimator_map
from trainlib.optimizers import optimizer_map
from trainlib.dataloaders import dataloader_map
from trainlib.utils.session import seed_all_backends
from trainlib.components.loss import loss_comp_map
from trainlib.components.optimizer import optimizer_comp_map


def get_cls_from_map(
    object_map: Mapping[str, type[Any]],
    object_name: str,
    object_str: str,
) -> type[Any]:
    """
    Look up a registered class, reporting the available names on failure.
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

    Other strings and values are preserved. Component names may occur under
    arbitrary constructor argument names or inside nested collections.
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


def prepare_run(run: Run) -> Run:
    """
    Fill execution defaults and check a completed, serializable run recipe.

    Apply common fields and any custom build function before calling this.
    Component arguments remain explicit; their constructor defaults are owned
    by the registered implementation, not inferred from live instances.
    """

    unknown = run.keys() - Run.__annotations__.keys()
    if unknown:
        raise ValueError(f"Unknown run fields: {sorted(unknown)}")

    values: Run = {
        "name": "run",
        "seed": 0,
        "val_loss": None,
        "measure": None,
        "measure_channel": None,
        "reporter": {"name": "reporter", "kwargs": {}},
        "dataset_split_fracs": {"train": 1.0},
        "dataset_split_kwargs": {},
        "auxiliary_splits": [],
        "device": None,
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
            "Run fields must be JSON-compatible descriptions"
        ) from error

    if not isinstance(values["name"], str) or not values["name"]:
        raise ValueError("Run name must be non-empty")
    if "method" in values and (
        not isinstance(values["method"], str) or not values["method"]
    ):
        raise ValueError("Method grouping label must be non-empty")

    seed = values["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32)")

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
        "dataset": dataset_map,
        "dataloader": dataloader_map,
    }
    for field, registry in registries.items():
        description = values.get(field)
        if description is None and field in {"val_loss", "measure"}:
            continue

        if not isinstance(description, dict) or not isinstance(
            description.get("name"), str
        ):
            raise ValueError(f"Run requires a named {field} description")

        if description.keys() - {"name", "kwargs"}:
            raise ValueError(f"Unknown {field} description fields")

        description.setdefault("kwargs", {})
        if not isinstance(description["kwargs"], dict):
            raise ValueError(f"{field} kwargs must be a mapping")

        get_cls_from_map(registry, description["name"], field)

    fractions = values["dataset_split_fracs"]
    if not isinstance(fractions, dict) or "train" not in fractions:
        raise ValueError("Dataset splits must include train")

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
        raise ValueError(
            "Named split fractions must sum to one, with train > 0"
        )

    # JSON object key order must not affect which examples enter each split.
    values["dataset_split_fracs"] = {
        name: fractions[name]
        for name in (
            "train",
            "val",
            *sorted(fractions.keys() - {"train", "val"}),
        )
        if name in fractions
    }
    if not isinstance(values["dataset_split_kwargs"], dict):
        raise ValueError("Dataset split kwargs must be a mapping")

    auxiliary = values["auxiliary_splits"]
    if (
        not isinstance(auxiliary, list)
        or any(
            not isinstance(name, str)
            or name in {"train", "val"}
            or name not in fractions
            or fractions[name] <= 0
            for name in auxiliary
        )
        or len(auxiliary) != len(set(auxiliary))
    ):
        raise ValueError(
            "Auxiliary splits must name distinct additional splits"
        )

    return values


def _construct(
    description: Component,
    registry: Mapping[str, type[Any]],
    kind: str,
    component_map: Mapping[str, type[Any]] | None = None,
    **extra: Any,
) -> Any:
    """
    Instantiate a registered description with optional supplied dependencies.
    """

    cls = get_cls_from_map(registry, description["name"], kind)
    kwargs = description.get("kwargs", {})
    if component_map is not None:
        kwargs = resolve_components(kwargs, component_map, kind)

    return cls(**{**kwargs, **extra})


def construct_run(
    run: Run,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """
    Construct fresh Trainer/train arguments and named evaluation loaders.

    The input is a completed recipe from prepare_run. Seeding precedes all
    construction. Data and splits are created before the estimator so model
    architecture choices do not change the data drawn for a shared seed.
    Evaluation loaders retain all examples, do not shuffle, and omit custom
    training samplers.
    """

    seed_all_backends(run["seed"])
    dataset = _construct(run["dataset"], dataset_map, "dataset")
    fractions = run["dataset_split_fracs"]
    splits = dataset.split(
        fracs=list(fractions.values()), **run["dataset_split_kwargs"]
    )

    datasets = dict(zip(fractions, splits, strict=True))
    if not len(datasets["train"]):
        raise ValueError("Training split must contain samples")
    if any(not len(datasets[name]) for name in run["auxiliary_splits"]):
        raise ValueError("Requested auxiliary splits must contain samples")

    loader = run["dataloader"]
    train_loader = _construct(
        loader, dataloader_map, "dataloader", dataset=datasets["train"]
    )
    eval_kwargs = {
        key: value
        for key, value in loader["kwargs"].items()
        if key not in {"sampler", "batch_sampler", "shuffle", "drop_last"}
    }
    eval_kwargs.update(shuffle=False, drop_last=False)

    evaluation = {
        name: _construct(
            {"name": loader["name"], "kwargs": eval_kwargs},
            dataloader_map,
            "dataloader",
            dataset=data,
        )
        for name, data in datasets.items()
        if len(data)
    }

    estimator = _construct(run["estimator"], estimator_map, "estimator")
    optimizer = _construct(
        run["optimizer"], optimizer_map, "optimizer", optimizer_comp_map
    )
    loss = _construct(run["loss"], loss_map, "loss", loss_comp_map)
    val_loss = (
        _construct(run["val_loss"], loss_map, "validation loss", loss_comp_map)
        if run["val_loss"] is not None
        else None
    )

    measure = (
        _construct(run["measure"], measure_map, "measure")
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
    reporter = _construct(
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
        "aux_loaders": [evaluation[name] for name in run["auxiliary_splits"]],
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

    return trainer_args, train_args, evaluation
