"""Example dataset backed by Torch tensors."""

import torch
from torch import Tensor

from trainlib.datasets.memory import RandomXYDataset


class TorchRandomXYDataset(RandomXYDataset[Tensor]):
    def _normal(self, count: int, width: int) -> Tensor:
        return torch.randn((count, width))
