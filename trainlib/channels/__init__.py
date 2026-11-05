"""Registered channels."""

from typing import Any

from trainlib.channel import Channel
from trainlib.registry import ClassRegistry
from trainlib.utils.text import camel_to_snake
from trainlib.channels.loss import LossChannel
from trainlib.channels.duration import DurationChannel
from trainlib.channels.regression import (
    RegressionChannel,
    RegressionObservation,
)

_channels: list[type[Channel[Any, Any]]] = [
    LossChannel,
    DurationChannel,
    RegressionChannel,
]

channel_map = ClassRegistry(
    "trainlib.channels",
    Channel,
    {camel_to_snake(_channel.__name__): _channel for _channel in _channels},
)
