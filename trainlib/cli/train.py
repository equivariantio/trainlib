import gc
import json
import argparse
from typing import Any
from argparse import _SubParsersAction

import torch

from trainlib.trainer import Trainer
from trainlib.datasets import dataset_map
from trainlib.estimator import Estimator
from trainlib.loss import Loss
from trainlib.optimizer import Optimizer
from trainlib.estimators import estimator_map
from trainlib.dataloaders import dataloader_map


def prepare_run() -> None:
    # prepare cuda memory
    memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
    print(f"CUDA allocated: {memory_allocated}GB")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def run(
    estimator_name: str,
    dataset_name: str,
    dataloader_name: str,
    estimator_kwargs: dict[str, Any] | None = None,
    dataset_kwargs: dict[str, Any] | None = None,
    dataset_split_fracs: dict[str, Any] | None = None,
    dataset_split_kwargs: dict[str, Any] | None = None,
    dataloader_kwargs: dict[str, Any] | None = None,
    trainer_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    load_only: bool = False,
    *,
    loss: Loss | dict[str, Any],
    optimizer: Optimizer | dict[str, Any],
    validation_loss: Loss | dict[str, Any] | None = None,
) -> Trainer | Estimator:

    loss = Loss.from_config(loss) if isinstance(loss, dict) else loss
    optimizer = (
        Optimizer.from_config(optimizer) if isinstance(optimizer, dict)
        else optimizer
    )
    validation_loss = (
        Loss.from_config(validation_loss) if isinstance(validation_loss, dict)
        else validation_loss
    )
    if not isinstance(loss, Loss) or not isinstance(optimizer, Optimizer):
        raise TypeError("Supply explicit Loss and Optimizer objects or configs")

    try:
        estimator_cls = estimator_map[estimator_name]
    except KeyError as err:
        raise ValueError(
            f"Invalid estimator name '{estimator_name}',"
            f"must be one of {estimator_map.keys()}"
        ) from err

    try:
        dataset_cls = dataset_map[dataset_name]
    except KeyError as err:
        raise ValueError(
            f"Invalid dataset name '{dataset_name}',"
            f"must be one of {dataset_map.keys()}"
        ) from err

    try:
        dataloader_cls = dataloader_map[dataloader_name]
    except KeyError as err:
        raise ValueError(
            f"Invalid dataloader name '{dataloader_name}',"
            f"must be one of {dataloader_map.keys()}"
        ) from err

    estimator_kwargs = estimator_kwargs or {}
    dataset_kwargs = dataset_kwargs or {}
    dataset_split_fracs = dataset_split_fracs or {}
    dataset_split_kwargs = dataset_split_kwargs or {}
    dataloader_kwargs = dataloader_kwargs or {}
    trainer_kwargs = trainer_kwargs or {}
    train_kwargs = train_kwargs or {}

    default_estimator_kwargs = {}
    default_dataset_kwargs = {}
    default_dataset_split_kwargs = {}
    default_dataset_split_fracs = {"train": 1.0, "val": 0.0, "aux": []}
    default_dataloader_kwargs = {}
    default_trainer_kwargs = {}
    default_train_kwargs = {}

    estimator_kwargs = {**default_estimator_kwargs, **estimator_kwargs}
    dataset_kwargs = {**default_dataset_kwargs, **dataset_kwargs}
    dataset_split_kwargs = {**default_dataset_split_kwargs, **dataset_split_kwargs}
    dataset_split_fracs = {**default_dataset_split_fracs, **dataset_split_fracs}
    dataloader_kwargs = {**default_dataloader_kwargs, **dataloader_kwargs}
    trainer_kwargs = {**default_trainer_kwargs, **trainer_kwargs}
    train_kwargs = {**default_train_kwargs, **train_kwargs}

    estimator = estimator_cls(**estimator_kwargs)
    dataset = dataset_cls(**dataset_kwargs)
    train_dataset, val_dataset, *aux_datasets = dataset.split(
        fracs=[
            dataset_split_fracs["train"],
            dataset_split_fracs["val"],
            *dataset_split_fracs["aux"]
        ],
        **dataset_split_kwargs
    )
    train_loader = dataloader_cls(train_dataset, **dataloader_kwargs)
    val_loader = dataloader_cls(val_dataset, **dataloader_kwargs)
    aux_loaders = [
        dataloader_cls(aux_dataset, **dataloader_kwargs)
        for aux_dataset in aux_datasets
    ]

    trainer = Trainer(
        estimator,
        loss=loss,
        optimizer=optimizer,
        validation_loss=validation_loss,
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
