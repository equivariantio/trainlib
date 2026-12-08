"""Shared data, variants, and reports for the repeated regression examples."""

from typing import Literal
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

FEATURES = 3
CONTEXT_LENGTH = 8


class RegressionDataset(TupleDataset[np.ndarray]):
    """Sample short contexts whose order determines a noisy scalar target."""

    def __init__(
        self,
        layout: Literal["flat", "channels_first", "sequence"] = "sequence",
    ) -> None:
        x = np.random.standard_normal((448, CONTEXT_LENGTH, FEATURES)).astype(
            np.float32
        )
        x[:, 1:] += 0.4 * x[:, :-1]
        noise = np.random.standard_normal((448, 1)).astype(np.float32)
        y = (
            np.sin(x[:, -1, :1])
            + _context_contribution(x)[:, None]
            + 0.1 * noise
        )

        if layout == "flat":
            x = x.reshape(len(x), -1)
        elif layout == "channels_first":
            x = x.swapaxes(1, 2)
        elif layout != "sequence":
            raise ValueError(f"Unknown regression layout: {layout}")
        super().__init__(SequenceDomain(list(zip(x, y, strict=True))))


def _context_contribution(inputs: np.ndarray) -> np.ndarray:
    return 0.4 * inputs[:, -3, 1] - 0.3 * inputs[:, 0, 0]


def response_recovery(records):
    """The only custom plot: expose the known sinusoidal contribution."""
    observations = records.values(
        RegressionChannel, session="final", group="test"
    )
    inputs = np.concatenate([o.inputs for o in observations])
    if inputs.ndim == 2:
        inputs = inputs.reshape(-1, CONTEXT_LENGTH, FEATURES)
    elif inputs.shape[1] == FEATURES:
        inputs = inputs.swapaxes(1, 2)
    actual, predicted = RegressionChannel.prediction_pair(observations)

    x0 = inputs[:, -1, 0]
    context = _context_contribution(inputs)
    actual, predicted = actual[:, 0] - context, predicted[:, 0] - context

    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    grid = np.linspace(x0.min(), x0.max(), 200)

    axes[0].plot(grid, np.sin(grid), color="black", label="Known response")
    axes[0].scatter(x0, actual, s=10, alpha=0.35, label="Noisy observation")
    axes[0].scatter(x0, predicted, s=10, alpha=0.65, label="Model")
    axes[0].set(xlabel="Latest x₀", ylabel="Response minus lagged terms")
    axes[0].legend()
    axes[1].scatter(x0, predicted - np.sin(x0), s=12, alpha=0.65)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set(xlabel="Latest x₀", ylabel="Error against noiseless response")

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
    architectures = (
        (
            "mlp",
            "flat",
            {"input_dim": CONTEXT_LENGTH * FEATURES, "hidden_dims": [32, 32]},
        ),
        ("lstm", "channels_first", {"hidden_dim": 16, "num_layers": 1}),
        (
            "sequence_transformer",
            "sequence",
            {
                "d_model": 16,
                "nhead": 2,
                "num_layers": 1,
                "dim_feedforward": 32,
                "max_length": CONTEXT_LENGTH,
                "dropout": 0.0,
            },
        ),
    )
    variants: dict[str, TrainRunConfig] = {
        name: {
            "estimator": {
                "name": name,
                "kwargs": {"input_dim": FEATURES, "output_dim": 1, **options},
            },
            "data": {
                "dataset": {
                    "name": "example_regression",
                    "kwargs": {"layout": layout},
                },
            },
        }
        for name, layout, options in architectures
    }
    common: TrainRunConfig = {
        "measures": {
            "regression_channel": {
                "name": "regression_measure",
                "kwargs": {"capture_inputs": True},
            },
        },
        "data": {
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
            ("regression/lstm", "regression/sequence_transformer"),
            "regression/mlp",
        ),
        metadata={"example_version": 10},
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
