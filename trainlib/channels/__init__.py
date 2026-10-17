from typing import Any

from trainlib.channel import Channel
from trainlib.utils.text import camel_to_snake
from trainlib.channels.loss import LossChannel
from trainlib.channels.duration import DurationChannel
from trainlib.channels.regression import (
    RegressionChannel,
    RegressionObservation,
)

_channels: list[type[Channel[Any, Any]]] = [
    LossChannel, DurationChannel, RegressionChannel,
]

channel_map: dict[str, type[Channel[Any, Any]]] = {
    camel_to_snake(_channel.__name__): _channel
    for _channel in _channels
}
