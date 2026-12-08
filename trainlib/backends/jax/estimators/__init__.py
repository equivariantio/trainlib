"""Registered JAX estimators. Config constructors receive a seeded ``rngs``."""

from trainlib.registry import ClassRegistry
from trainlib.utils.text import camel_to_snake
from trainlib.backends.jax.estimator import JaxEstimator
from trainlib.backends.jax.estimators.mlp import MLP as MLP
from trainlib.backends.jax.estimators.rnn import LSTM, ConvGRU, MultiheadLSTM
from trainlib.backends.jax.estimators.transformer import (
    SequenceTransformer,
    SequenceObjectiveData,
)

_estimators = (MLP, LSTM, MultiheadLSTM, ConvGRU, SequenceTransformer)

estimator_map: ClassRegistry[JaxEstimator] = ClassRegistry(
    "trainlib.backends.jax.estimators",
    JaxEstimator,
    {camel_to_snake(cls.__name__): cls for cls in _estimators},
)
