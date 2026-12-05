import logging
from collections.abc import Callable

import torch
from torch import nn, Tensor

from trainlib.objective import SupervisedObjectiveData
from trainlib.estimators.mlp import dense_layer_widths
from trainlib.backends.torch.estimator import SupervisedTorchEstimator

logger: logging.Logger = logging.getLogger(__name__)


class MLP[D: SupervisedObjectiveData[Tensor, Tensor]](
    SupervisedTorchEstimator[D]
):
    """Base multi-layer perceptron (MLP) architecture."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: list[int] | None = None,
        norm_layer: Callable[..., nn.Module] | None = None,
        activation_fn: Callable[..., nn.Module] | None = None,
        inplace: bool = False,
        bias: bool = True,
        dropout: float = 0.0,
        verbose: bool = True,
    ) -> None:
        """MLP constructor.

        Parameters:
            input_dim: dimensionality of the input
            output_dim: dimensionality of the output
            hidden_dims: dimensionalities of hidden layers
            norm_layer: normalization layer module
            activation_fn: activation function
            inplace:
            bias: whether to
            dropout: dropout probability
            verbose: whether to enable verbose logging
        """
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dims = hidden_dims or []
        self.norm_layer = norm_layer
        self.activation_fn = activation_fn or nn.ReLU

        # self._layers: nn.ModuleList = nn.ModuleList()
        self._layers = []

        widths = dense_layer_widths(input_dim, self.hidden_dims, output_dim)
        for layer_in_dim, layer_out_dim in widths[:-1]:
            hidden_layer = nn.Linear(layer_in_dim, layer_out_dim, bias=bias)
            self._layers.append(hidden_layer)

            if norm_layer is not None:
                self._layers.append(norm_layer(layer_out_dim))

            self._layers.append(self.activation_fn(inplace=inplace))
            self._layers.append(nn.Dropout(dropout, inplace=inplace))

        self._layers.append(nn.Linear(*widths[-1]))
        self._net = nn.Sequential(*self._layers)

        if verbose:
            self.log_arch()

    def _clamp_rand(self, x: Tensor) -> Tensor:
        return torch.clamp(
            x + (1.0 / 127.0) * (torch.rand_like(x) - 0.5),
            min=-1.0,
            max=1.0,
        )

    def forward(self, data: D) -> tuple[Tensor, ...]:
        inputs = data["inputs"]
        x = self._net(inputs)

        return (x,)

    def epoch_step(self) -> None:
        return None

    def log_arch(self) -> None:
        super().log_arch()

        logger.info(f"| > {self.input_dim=}")
        logger.info(f"| > {self.hidden_dims=}")
        logger.info(f"| > {self.output_dim=}")
