import gc
import json
import argparse
from typing import Any
from argparse import _SubParsersAction

import torch

from trainlib.run import RunSpec
from trainlib.trainer import Trainer
from trainlib.reporter import Reporter
from trainlib.estimator import Estimator
from trainlib.construction import ConfigRunBuilder
from trainlib.utils.session import seed_all_backends


def prepare_run() -> None:
    # prepare cuda memory
    memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
    print(f"CUDA allocated: {memory_allocated}GB")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gc.collect()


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
    seed: int | None = None,
    reporter_kwargs: dict[str, Any] | None = None,
) -> Trainer | Estimator:
    """
    Construct one supervised/unsupervised run from registered objects.

    Component names are resolved recursively inside loss/optimizer arguments.
    A seed applies before model/data creation and splitting. Evaluation loaders
    retain all examples and do not shuffle. Paths are relative to the working
    directory. load_only constructs the Trainer without performing training.
    """

    if seed is not None:
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        seed_all_backends(seed)

    component_config = {
        "estimator_name": estimator_name,
        "optimizer_name": optimizer_name,
        "loss_name": loss_name,
        "dataset_name": dataset_name,
        "dataloader_name": dataloader_name,
        "val_loss_name": val_loss_name,
        "estimator_kwargs": estimator_kwargs,
        "optimizer_kwargs": optimizer_kwargs,
        "loss_kwargs": loss_kwargs,
        "val_loss_kwargs": val_loss_kwargs,
        "dataset_kwargs": dataset_kwargs,
        "dataset_split_fracs": dataset_split_fracs,
        "dataset_split_kwargs": dataset_split_kwargs,
        "dataloader_kwargs": dataloader_kwargs,
        "trainer_kwargs": trainer_kwargs,
        "train_kwargs": train_kwargs,
    }
    
    builder = ConfigRunBuilder(component_config)
    components = builder(RunSpec(estimator_name, seed or 0))
    reporter = components.reporter

    if reporter is not None and reporter_kwargs is not None:
        raise ValueError("Provide reporter or reporter_kwargs, not both")

    reporting_options = {
        "tblog_dir": components.tblog_dir,
        "trace_graph": components.trace_graph,
        **(reporter_kwargs or {}),
    }

    if reporter is None:
        reporter = Reporter(**reporting_options)

    trainer = Trainer(
        estimator=components.estimator,
        optimizer=components.optimizer,
        loss=components.loss,
        val_loss=components.val_loss,
        measure=components.measure,
        reporter=reporter,
        device=components.device,
        chkpt_dir=components.chkpt_dir,
        tblog_dir=components.tblog_dir,
        trace_graph=components.trace_graph,
    )

    if load_only:
        return trainer

    return trainer.train(
        train_loader=components.train_loader,
        val_loader=components.val_loader,
        aux_loaders=components.aux_loaders,
        max_epochs=components.max_epochs,
        stop_after_epochs=components.stop_after_epochs,
        summarize_every=components.summarize_every,
        chkpt_every=components.chkpt_every,
        session_name=components.session_name,
        summary_writer=components.summary_writer,
        restore_best=components.restore_best,
    )


def run_from_json(
    parameters_json: str | None = None,
    parameters_file: str | None = None,
) -> Trainer | Estimator:
    if (parameters_json is None) == (parameters_file is None):
        raise ValueError(
            "Provide exactly one of parameters_json or parameters_file"
        )

    parameters: dict[str, Any]
    if parameters_json is not None:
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

    if not isinstance(parameters, dict):
        raise ValueError("Training parameters must be a JSON object")

    return run(**parameters)


def handle_train(args: argparse.Namespace) -> None:
    run_from_json(args.parameters_json, args.parameters_file)


def register_parser(subparsers: _SubParsersAction) -> None:
    parser = subparsers.add_parser("train", help="run training loop")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--parameters-json",
        type=str,
        help="Raw JSON string with train parameters",
    )
    source.add_argument(
        "--parameters-file",
        type=str,
        help="Path to JSON file with train parameters",
    )
    parser.set_defaults(func=handle_train)
