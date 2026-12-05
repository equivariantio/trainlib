"""Built-in Torch loss strategies and their config names."""

from trainlib.loss import Loss
from trainlib.registry import ClassRegistry
from trainlib.backends.torch.losses.simple import (
    SupervisedTorchLoss,
    UnsupervisedTorchLoss,
)
from trainlib.backends.torch.losses.composite import CompositeLoss

loss_map = ClassRegistry(
    "trainlib.losses",
    Loss,
    {
        "supervised_loss": SupervisedTorchLoss,
        "unsupervised_loss": UnsupervisedTorchLoss,
        "composite_loss": CompositeLoss,
    },
)
