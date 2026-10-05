import gc
import json
import argparse
from typing import Any
from argparse import _SubParsersAction

import torch

from trainlib.losses import loss_map
from trainlib.trainer import Trainer
from trainlib.datasets import dataset_map
from trainlib.estimator import Estimator
from trainlib.estimators import estimator_map
from trainlib.optimizers import optimizer_map
from trainlib.dataloaders import dataloader_map
from trainlib.components.loss import loss_comp_map
from trainlib.components.optimizer import optimizer_comp_map


def prepare_run() -> None:
    # prepare cuda memory
    memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
    print(f"CUDA allocated: {memory_allocated}GB")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def get_cls_from_map(
    object_map: dict[str, Any], object_name: str, object_str: str
) -> type[Any]:
    try:
        object_cls = object_map[object_name]
    except KeyError as err:
        raise ValueError(
            f"Invalid {object_str} name '{object_name}',"
            f"must be one of {object_map.keys()}"
        ) from err

    return object_cls


def resolve_components(
    value: Any, component_map: dict[str, type[Any]], component_kind: str
) -> Any:
    """
    Replace config string values recursively with registered components.

    This is a ``run`` helper function that operates recursively on possible
    config shapes, replacing recognized names that match a component in the
    ``component_map`` with the corresponding class reference. Other items in
    the config structure are left alone.
    """
    if isinstance(value, str) and value in component_map:
        return get_cls_from_map(component_map, value, component_kind)
    if isinstance(value, dict):
        return {
            key: resolve_components(item, component_map, component_kind)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            resolve_components(item, component_map, component_kind)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            resolve_components(item, component_map, component_kind)
            for item in value
        )
    return value


def run(
    estimator_name: str,
    optimizer_name: str,
    loss_name: str,
    dataset_name: str,
    dataloader_name: str,
    val_loss_name: str | None = None,
    estimator_kwargs: dict[str, Any] | None = None,
    optimizer_kwargs: dict[str, Any] | None = None,
    loss_kwargs: dict[str, Any] | None = None,
    val_loss_kwargs: dict[str, Any] | None = None,
    dataset_kwargs: dict[str, Any] | None = None,
    dataset_split_fracs: dict[str, Any] | None = None,
    dataset_split_kwargs: dict[str, Any] | None = None,
    dataloader_kwargs: dict[str, Any] | None = None,
    trainer_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    load_only: bool = False,
) -> Trainer | Estimator:
    estimator_cls = get_cls_from_map(
        estimator_map, estimator_name, "estimator"
    )
    optimizer_cls = get_cls_from_map(
        optimizer_map, optimizer_name, "optimizer"
    )
    loss_cls = get_cls_from_map(loss_map, loss_name, "loss")
    dataset_cls = get_cls_from_map(dataset_map, dataset_name, "dataset")
    dataloader_cls = get_cls_from_map(
        dataloader_map, dataloader_name, "dataloader"
    )
    val_loss_cls = loss_cls
    if val_loss_name is not None:
        val_loss_cls = get_cls_from_map(loss_map, val_loss_name, "val_loss")

    estimator_kwargs = estimator_kwargs or {}
    optimizer_kwargs = optimizer_kwargs or {}
    loss_kwargs = loss_kwargs or {}
    val_loss_kwargs = loss_kwargs if val_loss_kwargs is None else val_loss_kwargs
    dataset_kwargs = dataset_kwargs or {}
    dataset_split_fracs = dataset_split_fracs or {}
    dataset_split_kwargs = dataset_split_kwargs or {}
    dataloader_kwargs = dataloader_kwargs or {}
    trainer_kwargs = trainer_kwargs or {}
    train_kwargs = train_kwargs or {}

    default_estimator_kwargs = {}
    default_optimizer_kwargs = {}
    default_loss_kwargs = {}
    default_dataset_kwargs = {}
    default_dataset_split_kwargs = {}
    default_dataset_split_fracs = {"train": 1.0, "val": 0.0, "aux": []}
    default_dataloader_kwargs = {}
    default_trainer_kwargs = {}
    default_train_kwargs = {}

    estimator_kwargs = {**default_estimator_kwargs, **estimator_kwargs}
    optimizer_kwargs = {**default_optimizer_kwargs, **optimizer_kwargs}
    loss_kwargs = {**default_loss_kwargs, **loss_kwargs}
    val_loss_kwargs = {**default_loss_kwargs, **val_loss_kwargs}
    dataset_kwargs = {**default_dataset_kwargs, **dataset_kwargs}
    dataset_split_kwargs = {
        **default_dataset_split_kwargs,
        **dataset_split_kwargs,
    }
    dataset_split_fracs = {
        **default_dataset_split_fracs,
        **dataset_split_fracs,
    }
    dataloader_kwargs = {**default_dataloader_kwargs, **dataloader_kwargs}
    trainer_kwargs = {**default_trainer_kwargs, **trainer_kwargs}
    train_kwargs = {**default_train_kwargs, **train_kwargs}

    optimizer_kwargs = resolve_components(
        optimizer_kwargs, optimizer_comp_map, "optimizer component"
    )
    loss_kwargs = resolve_components(
        loss_kwargs, loss_comp_map, "loss component"
    )
    val_loss_kwargs = resolve_components(
        val_loss_kwargs, loss_comp_map, "loss component"
    )

    estimator = estimator_cls(**estimator_kwargs)
    optimizer = optimizer_cls(**optimizer_kwargs)
    loss = loss_cls(**loss_kwargs)
    val_loss = val_loss_cls(**val_loss_kwargs)
    dataset = dataset_cls(**dataset_kwargs)
    train_dataset, val_dataset, *aux_datasets = dataset.split(
        fracs=[
            dataset_split_fracs["train"],
            dataset_split_fracs["val"],
            *dataset_split_fracs["aux"],
        ],
        **dataset_split_kwargs,
    )
    train_loader = dataloader_cls(train_dataset, **dataloader_kwargs)

    # Little extra control on evaluation loaders; no shuffle, keep all samples
    eval_loader_kwargs = {
        k: v for k, v in dataloader_kwargs.items()
        if k not in {"sampler", "batch_sampler", "shuffle", "drop_last"}
    }
    eval_loader_kwargs.update(shuffle=False, drop_last=False)
    val_loader = (
        dataloader_cls(val_dataset, **eval_loader_kwargs)
        if len(val_dataset) else None
    )
    aux_loaders = [
        dataloader_cls(aux_dataset, **eval_loader_kwargs)
        for aux_dataset in aux_datasets
    ]

    trainer = Trainer(
        estimator=estimator,
        optimizer=optimizer,
        loss=loss,
        val_loss=val_loss,
        **trainer_kwargs,
    )

    if load_only:
        return trainer

    return trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        aux_loaders=aux_loaders,
        **train_kwargs,
    )


def run_from_json(
    parameters_json: str | None = None,
    parameters_file: str | None = None,
) -> Trainer | Estimator:
    if not (parameters_json or parameters_file):
        raise ValueError("parameter json or file required")

    parameters: dict[str, Any]
    if parameters_json:
        try:
            parameters = json.loads(parameters_json)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format: {e}") from e
        except Exception as e:
            raise ValueError(f"Error loading JSON parameters: {e}") from e

    elif parameters_file:
        try:
            with open(parameters_file, encoding="utf-8") as f:
                parameters = json.load(f)
        except FileNotFoundError as e:
            raise ValueError(f"JSON file not found: {parameters_file}") from e
        except Exception as e:
            raise ValueError(f"Error loading JSON parameters: {e}") from e

    return run(**parameters)


def handle_train(args: argparse.Namespace) -> None:
    run_from_json(args.parameters_json, args.parameters_file)


def register_parser(subparsers: _SubParsersAction) -> None:
    parser = subparsers.add_parser("train", help="run training loop")
    parser.add_argument(
        "--parameters-json",
        type=str,
        help="Raw JSON string with train parameters",
    )
    parser.add_argument(
        "--parameters-file",
        type=str,
        help="Path to JSON file with train parameters",
    )
    parser.set_defaults(func=handle_train)
