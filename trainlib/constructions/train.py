"""Preparation and component assembly for standard training runs."""

import json
from typing import Any

from trainlib.losses import loss_map
from trainlib.channels import channel_map
from trainlib.measures import measure_map
from trainlib.reporters import reporter_map
from trainlib.estimators import estimator_map
from trainlib.optimizers import optimizer_map
from trainlib.runs.train import TrainRun
from trainlib.construction import (
    get_cls_from_map,
    _prepare_component,
    construct_component,
)
from trainlib.utils.config import merge_config
from trainlib.utils.session import seed_all_backends
from trainlib.components.loss import loss_comp_map
from trainlib.constructions.data import prepare_data, construct_data
from trainlib.components.optimizer import optimizer_comp_map


def prepare_train_run(run: TrainRun) -> TrainRun:
    """Fill and check a complete run config object.

    The provided ``TrainRun`` instance should include all desired components
    for the run instance in question. This function then extends that object
    with default settings and performs consistency checks on key attributes.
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

    available = prepare_data(values.get("data"))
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


def construct_train_run(
    run: TrainRun,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct Trainer/train arguments, including named evaluation loaders.

    The expected input is a complete run output from a call to
    ``prepare_train_run``, which produces a self-consistent, ready-to-go
    TrainRun config (which is serializable). This function *builds* the actual
    component objects using using that prepared spec, and readies them in the
    form expected by ``Trainer`` construction (the ``trainer_args``) and by the
    loop ``Trainer.train(...)`` (the ``train_args``).
    """
    # apply seed prior to any initialization
    seed_all_backends(run["seed"])

    train_loader, evaluation = construct_data(run["data"])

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
