"""Run the repeated regression example with JAX, NNX, and Optax."""

from trainlib.runs.jax import JaxTrainRun, JaxTrainRunConfig
from repeated_regression import run_regression, argument_parser

if __name__ == "__main__":
    parser = argument_parser("jax")
    parser.add_argument("--jit-batch", action="store_true")
    args = parser.parse_args()
    settings: JaxTrainRunConfig = {
        "optimizer": {
            "name": "simple_optimizer",
            "kwargs": {
                "transformation": {
                    "name": "adam",
                    "kwargs": {"learning_rate": 0.01},
                },
            },
        },
        "loss": {
            "name": "supervised_loss",
            "kwargs": {"criterion": "squared_error"},
        },
        "reporter": {"name": "reporter", "kwargs": {"console": False}},
        "jit_batch": args.jit_batch,
    }
    run_regression(args, JaxTrainRun, settings)
