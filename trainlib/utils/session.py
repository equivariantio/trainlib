import random

import numpy as np
import torch
from torch import Tensor
from torch.utils import _pytree as pytree


def seed_all_backends(seed: int | Tensor | None = None) -> None:
    """Sets all python, numpy and pytorch seeds."""

    if seed is None:
        seed = int(torch.randint(1000000, size=(1,)))
    else:
        seed = int(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_same_device[T](tree: T, device: str) -> T:
    return pytree.tree_map(
        lambda x: x.to(device) if isinstance(x, torch.Tensor) else x,
        tree,
    )
