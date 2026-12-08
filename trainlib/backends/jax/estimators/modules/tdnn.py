"""Time-delay convolution on channel-last NNX sequences."""

from jax import Array
from flax import nnx

from trainlib.estimators.sequence import temporal_receptive_field


class TDNNLayer(nnx.Module):
    """Apply a weight-normalized dilated convolution over time."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        lookahead: int = 0,
        pad: bool = True,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.receptive_field = temporal_receptive_field(kernel_size, dilation)
        if not 0 <= lookahead < self.receptive_field:
            raise ValueError("Lookahead must be within the receptive field")

        padding = (
            [(self.receptive_field - 1 - lookahead, lookahead)]
            if pad
            else "VALID"
        )
        self.conv = nnx.WeightNorm(
            nnx.Conv(
                input_channels,
                output_channels,
                (kernel_size,),
                kernel_dilation=(dilation,),
                padding=padding,
                rngs=rngs,
            ),
            rngs=rngs,
        )

    def __call__(self, inputs: Array) -> Array:
        """Convolve inputs shaped ``[..., time, channels]``."""
        return self.conv(inputs)
