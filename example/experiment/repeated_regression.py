"""Repeated regression using defaults and one domain-specific figure."""

from argparse import ArgumentParser

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch import nn, Tensor
from domainlib.domain import SequenceDomain
from domainlib.dataset import TupleDataset

from trainlib.channels import RegressionChannel
from trainlib.datasets import dataset_map
from trainlib.plotters import RegressionPlotter
from trainlib.cli.train import run_from_json
from trainlib.estimator import Estimator
from trainlib.objective import SupervisedObjectiveData
from trainlib.run_group import RunGroup
from trainlib.estimators import estimator_map
from trainlib.experiment import Experiment
from trainlib.runs.train import TrainRun

type D = SupervisedObjectiveData[Tensor, Tensor]


class Regressor(Estimator[D]):
    def __init__(self, widths: list[int]) -> None:
        super().__init__()
        layers = []
        previous = 3

        for width in widths:
            layers.extend([nn.Linear(previous, width), nn.Tanh()])
            previous = width

        self.net = nn.Sequential(*layers, nn.Linear(previous, 1))

    def forward(self, data: D) -> tuple[Tensor, ...]:
        return (self.net(data["inputs"]),)


class RegressionDataset(TupleDataset):
    def __init__(self) -> None:
        # Construction seeds backends and creates data before the estimator.
        x = torch.randn(448, 3)
        y = x[:, :1].sin() + 0.4 * x[:, 1:2] + 0.1 * torch.randn(448, 1)
        super().__init__(SequenceDomain(list(zip(x, y))))


# Custom implementations must be registered before construction or replay.
estimator_map["example_regressor"] = Regressor
dataset_map["example_regression"] = RegressionDataset


def response_recovery(records):
    """The only custom plot: expose the known sinusoidal contribution."""
    observations = records.values(
        RegressionChannel, session="final", group="test"
    )
    inputs = np.concatenate([o.inputs for o in observations])
    actual, predicted = RegressionChannel.prediction_pair(observations)

    x0, x1 = inputs[:, 0], inputs[:, 1]
    actual, predicted = actual[:, 0] - 0.4 * x1, predicted[:, 0] - 0.4 * x1

    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    grid = np.linspace(x0.min(), x0.max(), 200)

    axes[0].plot(grid, np.sin(grid), color="black", label="Known response")
    axes[0].scatter(x0, actual, s=10, alpha=0.35, label="Noisy observation")
    axes[0].scatter(x0, predicted, s=10, alpha=0.65, label="Model")
    axes[0].set(xlabel="x₀", ylabel="Response minus 0.4 x₁")
    axes[0].legend()
    axes[1].scatter(x0, predicted - np.sin(x0), s=12, alpha=0.65)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set(xlabel="x₀", ylabel="Error against noiseless response")

    return fig


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--output", default="runs/regression-example")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-tensorboard", action="store_true")
    parser.add_argument(
        "--replay", help="Replay a saved run using this example's registry"
    )

    args = parser.parse_args()
    if args.replay:
        run_from_json(parameters_file=args.replay, output=args.output)
        raise SystemExit(0)

    configurations = {
        "mlp-small": [8],
        "mlp-medium": [32, 32],
        "mlp-large": [64, 64, 32],
    }

    variants = {
        name: {
            "estimator": {
                "name": "example_regressor",
                "kwargs": {"widths": widths},
            },
        }
        for name, widths in configurations.items()
    }

    group = RunGroup(
        TrainRun,
        variants,
        common={
            "device": "cpu",
            "optimizer": {
                "name": "simple_optimizer",
                "kwargs": {
                    "optimizer_comp": "adam",
                    "optimizer_kwargs": {"lr": 0.01},
                },
            },
            "loss": {
                "name": "supervised_loss",
                "kwargs": {
                    "loss_comp": "mse_loss",
                    "loss_kwargs": {"reduction": "mean"},
                },
            },
            "measure_channel": "regression_channel",
            "measure": {
                "name": "regression_measure",
                "kwargs": {"capture_inputs": True},
            },
            "data": {
                "dataset": {"name": "example_regression"},
                "dataloader": {
                    "name": "supervised_data_loader",
                    "kwargs": {"batch_size": 32, "shuffle": True},
                },
                "split": {
                    "fracs": {
                        "train": 256 / 448,
                        "val": 64 / 448,
                        "test": 128 / 448,
                    },
                    "kwargs": {"shuffle_strata": False},
                },
            },
            "reporter": {
                "name": "reporter",
                "kwargs": {
                    "console": False,
                    "tensorboard": not args.no_tensorboard,
                },
            },
            "trace_graph": not args.no_tensorboard,
            "max_epochs": args.epochs,
            "stop_after_epochs": 8,
            "summarize_every": 5,
        },
    )

    experiment = Experiment(
        args.output,
        {"regression": group},
        seeds=args.seeds,
        plotter_cls=RegressionPlotter,
        figures={"response-recovery": response_recovery},
        comparisons=dict.fromkeys(
            ("regression/mlp-medium", "regression/mlp-large"),
            "regression/mlp-small",
        ),
        metadata={"example_version": 8},
    )

    if not args.analyze:
        experiment.run(
            resume=args.resume,
            analyze=False,
            progress=not args.quiet,
            console=not args.quiet,
        )

    experiment.analyze(
        groups=["test"],
        metrics=["regression.mse", "regression.mae", "regression.r2"],
        publication={"directions": {"regression.r2": "max"}},
        regenerate_runs=args.analyze,
    )
