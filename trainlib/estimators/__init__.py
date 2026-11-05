"""Registered estimators."""

from trainlib.registry import ClassRegistry
from trainlib.estimator import Estimator
from trainlib.utils.text import camel_to_snake
from trainlib.estimators.mlp import MLP
from trainlib.estimators.rnn import LSTM, ConvGRU, MultiheadLSTM
from trainlib.estimators.transformer import (
    SequenceTransformer,
    SequenceObjectiveData,
)

_estimators: list[type[Estimator]] = [
    MLP,
    SequenceTransformer,
    LSTM,
    MultiheadLSTM,
    ConvGRU,
]
estimator_map = ClassRegistry(
    "trainlib.estimators",
    Estimator,
    {
        camel_to_snake(_estimator.__name__): _estimator
        for _estimator in _estimators
    },
)
