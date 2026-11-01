import argparse
from pathlib import Path
from argparse import _SubParsersAction

from trainlib.trainer import Trainer
from trainlib.estimator import Estimator
from trainlib.cli.config import add_parameters, read_parameters
from trainlib.runs.train import TrainRun
from trainlib.utils.artifacts import write_json
from trainlib.constructions.train import prepare_train_run, construct_train_run


def run(
    config: TrainRun,
    *,
    load_only: bool = False,
    output: str | Path | None = None,
) -> Trainer | Estimator:
    """Construct one supervised/unsupervised run from registered objects.

    Component names are resolved recursively inside loss/optimizer arguments.
    A seed applies before model/data creation and splitting. Evaluation loaders
    retain all examples and do not shuffle. Paths are relative to the working
    directory. load_only constructs the Trainer without performing training.
    """
    recipe = prepare_train_run(config)
    execution = dict(recipe)
    if output is not None:
        directory = Path(output)
        execution["chkpt_dir"] = str(directory / "checkpoints")
        execution["tblog_dir"] = str(directory / "tensorboard")
        write_json(directory / "config.json", recipe)

    trainer_args, train_args = construct_train_run(execution)
    trainer = Trainer(**trainer_args)
    if load_only:
        return trainer

    return trainer.train(**train_args)


def run_from_json(
    parameters_json: str | None = None,
    parameters_file: str | None = None,
    *,
    load_only: bool = False,
    output: str | Path | None = None,
) -> Trainer | Estimator:
    parameters = read_parameters(parameters_json, parameters_file)
    return run(parameters, load_only=load_only, output=output)


def handle_train(args: argparse.Namespace) -> None:
    run_from_json(
        args.parameters_json,
        args.parameters_file,
        load_only=args.load_only,
        output=args.output,
    )


def register_parser(subparsers: _SubParsersAction) -> None:
    parser = subparsers.add_parser("train", help="run training loop")
    add_parameters(parser)
    parser.add_argument(
        "--output", help="Override checkpoint and TensorBoard root"
    )
    parser.add_argument("--load-only", action="store_true")
    parser.set_defaults(func=handle_train)
