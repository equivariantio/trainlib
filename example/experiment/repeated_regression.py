"""Shared data, variants, and reports for the repeated regression examples."""

from argparse import Namespace, ArgumentParser

import numpy as np
import matplotlib.pyplot as plt
from domainlib.domain import SequenceDomain
from domainlib.dataset import TupleDataset

from trainlib.channels import RegressionChannel
from trainlib.datasets import dataset_map
from trainlib.plotters import RegressionPlotter
from trainlib.run_group import RunGroup
from trainlib.experiment import Experiment
from trainlib.runs.train import TrainRun, TrainRunConfig


class RegressionDataset(TupleDataset[np.ndarray]):
    """Sample a noisy sinusoidal response with two relevant inputs."""

    def __init__(self) -> None:
        x = np.random.standard_normal((448, 3)).astype(np.float32)
        noise = np.random.standard_normal((448, 1)).astype(np.float32)
        y = np.sin(x[:, :1]) + 0.4 * x[:, 1:2] + 0.1 * noise
        super().__init__(SequenceDomain(list(zip(x, y, strict=True))))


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


def argument_parser(backend: str) -> ArgumentParser:
    """Build the options shared by both backend examples."""
    parser = ArgumentParser()
    parser.add_argument("--output", default=f"runs/regression-{backend}")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def run_regression(
    args: Namespace, run_cls: type[TrainRun], backend_settings: TrainRunConfig
) -> None:
    """Run the same regression task with each backend's native components."""
    dataset_map["example_regression"] = RegressionDataset
    widths = {
        "mlp-small": [8],
        "mlp-medium": [32, 32],
        "mlp-large": [64, 64, 32],
    }
    variants: dict[str, TrainRunConfig] = {
        name: {
            "estimator": {
                "name": "mlp",
                "kwargs": {"hidden_dims": hidden_dims},
            },
        }
        for name, hidden_dims in widths.items()
    }
    common: TrainRunConfig = {
        "estimator": {
            "name": "mlp",
            "kwargs": {"input_dim": 3, "output_dim": 1},
        },
        "measures": {
            "regression_channel": {
                "name": "regression_measure",
                "kwargs": {"capture_inputs": True},
            },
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
        "max_epochs": args.epochs,
        "stop_after_epochs": 8,
        "summarize_every": 5,
        **backend_settings,
    }
    experiment = Experiment(
        args.output,
        {"regression": RunGroup(run_cls, variants, common=common)},
        expand={"seed": args.seeds},
        plotter_cls=RegressionPlotter,
        figures={"response-recovery": response_recovery},
        comparisons=dict.fromkeys(
            ("regression/mlp-medium", "regression/mlp-large"),
            "regression/mlp-small",
        ),
        metadata={"example_version": 9},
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
        progress=not args.quiet,
    )
