from typing import Any

import torch
from torch import nn, Tensor


class ModelWrapper(nn.Module):
    """
    Forward a positional batch dictionary to an estimator's keyword interface.

    This is mostly needed for TensorBoard translation during tracing; it calls
    ``forward`` with positional example inputs, but ``Estimators`` receive
    unpacked objective kwargs.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, batch: dict[str, Any]) -> tuple[Tensor, ...]:
        return self.model(**batch)


def get_grad_norm(model: nn.Module, p: int = 2) -> float:
    norm = 0
    for param in model.parameters():
        if not param.requires_grad or param.grad is None:
            continue
        grad_item = torch.abs(param.grad).pow(p).sum().item()
        norm += float(grad_item)

    return norm ** (1 / p)
