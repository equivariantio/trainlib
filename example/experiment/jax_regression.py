"""Run the repeated regression example with JAX, NNX, and Optax."""

from repeated_regression import run_regression, argument_parser

from trainlib.runs.jax import JaxTrainRun, JaxTrainRunConfig

if __name__ == "__main__":
    parser = argument_parser("jax")
    parser.add_argument("--no-jit-batch", action="store_true")
    args = parser.parse_args()
    settings: JaxTrainRunConfig = {
        "device": "cuda:0",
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
            "kwargs": {"loss_comp": "mse_loss"},
        },
        "reporter": {"name": "reporter", "kwargs": {"console": False}},
        "jit_batch": not args.no_jit_batch,
    }
    run_regression(args, JaxTrainRun, settings)
