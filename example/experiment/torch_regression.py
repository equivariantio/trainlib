"""Run the repeated regression example with PyTorch."""

from repeated_regression import run_regression, argument_parser

from trainlib.runs.torch import TorchTrainRun
from trainlib.runs.train import TrainRunConfig

if __name__ == "__main__":
    parser = argument_parser("torch")
    parser.add_argument("--no-tensorboard", action="store_true")
    args = parser.parse_args()
    settings: TrainRunConfig = {
        "device": "cuda:0",
        "optimizer": {
            "name": "simple_optimizer",
            "kwargs": {
                "optimizer_comp": "adam",
                "optimizer_kwargs": {"lr": 0.01},
            },
        },
        "loss": {
            "name": "supervised_loss",
            "kwargs": {"loss_comp": "mse_loss", "loss_kwargs": {}},
        },
        "reporter": {
            "name": "torch_reporter",
            "kwargs": {
                "console": False,
                "tensorboard": not args.no_tensorboard,
                "trace_graph": not args.no_tensorboard,
            },
        },
    }
    run_regression(args, TorchTrainRun, settings)
