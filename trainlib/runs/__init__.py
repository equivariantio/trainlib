"""Registered execution strategies for individual trials."""

from trainlib.run import Run
from trainlib.registry import ClassRegistry
from trainlib.runs.jax import JaxTrainRun
from trainlib.runs.torch import TorchTrainRun

run_map = ClassRegistry(
    "trainlib.runs",
    Run,
    {
        "train": TorchTrainRun,
        "torch_train": TorchTrainRun,
        "jax_train": JaxTrainRun,
    },
)
