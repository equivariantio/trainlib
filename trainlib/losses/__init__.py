"""Registered losses."""

from trainlib.loss import Loss
from trainlib.registry import ClassRegistry
from trainlib.losses.simple import SimpleLoss as SimpleLoss
from trainlib.losses.simple import SupervisedLoss as SupervisedLoss
from trainlib.losses.simple import UnsupervisedLoss as UnsupervisedLoss

loss_map = ClassRegistry("trainlib.losses", Loss, {})
