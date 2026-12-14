"""JAX implementations of the standard loss components.

Like with the ``torch`` backend components, we explicitly import and wrap
JAX/FLAX-provided loss implementations where possible to make registry and
typing more explicit. Those losses provided by PyTorch that *aren't* available
out-of-the-box from JAX are implemented from a few local primitives that ensure
we have uniform offerings across backends.
"""

from abc import abstractmethod
from typing import Unpack

import jax
import optax
import jax.numpy as jnp
from jax import nn, Array
from flax import nnx

from trainlib.registry import ClassRegistry
from trainlib.utils.text import camel_to_snake
from trainlib.backends.jax.loss import JaxLossComp, JaxLossKwargs


class SmoothL1LossKwargs(JaxLossKwargs, total=False):
    beta: float


class HuberLossKwargs(JaxLossKwargs, total=False):
    delta: float


class BCELossKwargs(JaxLossKwargs, total=False):
    weight: Array | None


class BCEWithLogitsLossKwargs(BCELossKwargs, total=False):
    pos_weight: Array | None


class CrossEntropyLossKwargs(JaxLossKwargs, total=False):
    weight: Array | None
    ignore_index: int
    label_smoothing: float


class _PairwiseLoss(JaxLossComp[[Array, Array]]):
    def __call__(self, inputs: Array, labels: Array) -> Array:
        values = self._values(inputs, labels)
        return self._reduce(values, values.size)

    @abstractmethod
    def _values(self, inputs: Array, labels: Array) -> Array: ...


class MSELoss(_PairwiseLoss):
    def _values(self, inputs: Array, labels: Array) -> Array:
        return optax.squared_error(inputs, labels)


def _absolute_error(inputs: Array, labels: Array) -> Array:
    error = inputs - labels
    return jnp.where(error == 0, 0, jnp.abs(error))


class L1Loss(_PairwiseLoss):
    def _values(self, inputs: Array, labels: Array) -> Array:
        return _absolute_error(inputs, labels)


class SmoothL1Loss(_PairwiseLoss):
    def __init__(self, **kwargs: Unpack[SmoothL1LossKwargs]) -> None:
        self.beta = kwargs.pop("beta", 1.0)
        if self.beta < 0:
            raise ValueError("Smooth L1 beta must be nonnegative")
        super().__init__(**kwargs)

    def _values(self, inputs: Array, labels: Array) -> Array:
        if self.beta == 0:
            return _absolute_error(inputs, labels)
        return optax.huber_loss(inputs, labels, delta=self.beta) / self.beta


class HuberLoss(_PairwiseLoss):
    def __init__(self, **kwargs: Unpack[HuberLossKwargs]) -> None:
        self.delta = kwargs.pop("delta", 1.0)
        if self.delta <= 0:
            raise ValueError("Huber delta must be positive")
        super().__init__(**kwargs)

    def _values(self, inputs: Array, labels: Array) -> Array:
        return optax.huber_loss(inputs, labels, delta=self.delta)


def _bce_log_terms(inputs: Array) -> tuple[Array, Array]:
    safe_p = jnp.where(inputs > 0, inputs, 1)
    safe_q = jnp.where(inputs < 1, inputs, 0)
    log_p = jnp.where(inputs > 0, jnp.maximum(jnp.log(safe_p), -100), -100)
    log_q = jnp.where(inputs < 1, jnp.maximum(jnp.log1p(-safe_q), -100), -100)
    return log_p, log_q


@jax.custom_jvp
def _binary_cross_entropy(inputs: Array, labels: Array) -> Array:
    log_p, log_q = _bce_log_terms(inputs)
    values = -(labels * log_p + (1 - labels) * log_q)
    valid = (inputs >= 0) & (inputs <= 1) & (labels >= 0) & (labels <= 1)
    return jnp.where(valid, values, jnp.nan)


@_binary_cross_entropy.defjvp
def _binary_cross_entropy_jvp(
    primals: tuple[Array, Array], tangents: tuple[Array, Array]
) -> tuple[Array, Array]:
    inputs, labels = primals
    input_tangent, label_tangent = tangents
    log_p, log_q = _bce_log_terms(inputs)
    # Match PyTorch's probability gradient at saturated inputs.
    denominator = jnp.maximum(inputs * (1 - inputs), 1e-12)
    gradient = (inputs - labels) / denominator
    tangent = gradient * input_tangent + (log_q - log_p) * label_tangent
    return _binary_cross_entropy(inputs, labels), tangent


class _WeightedBinaryLoss(_PairwiseLoss):
    def __init__(self, **kwargs: Unpack[BCELossKwargs]) -> None:
        weight = kwargs.pop("weight", None)
        super().__init__(**kwargs)
        self.weight = (
            None if weight is None else nnx.Variable(jnp.asarray(weight))
        )

    def _weighted(self, values: Array) -> Array:
        return values if self.weight is None else values * self.weight[...]


class BCELoss(_WeightedBinaryLoss):
    def _values(self, inputs: Array, labels: Array) -> Array:
        if inputs.shape != labels.shape:
            raise ValueError("Binary labels must match the inputs")
        values = _binary_cross_entropy(inputs, labels.astype(inputs.dtype))
        return self._weighted(values)


class BCEWithLogitsLoss(_WeightedBinaryLoss):
    def __init__(self, **kwargs: Unpack[BCEWithLogitsLossKwargs]) -> None:
        pos_weight = kwargs.pop("pos_weight", None)
        super().__init__(**kwargs)
        self.pos_weight = (
            None
            if pos_weight is None
            else nnx.Variable(jnp.asarray(pos_weight))
        )

    def _values(self, inputs: Array, labels: Array) -> Array:
        if inputs.shape != labels.shape:
            raise ValueError("Binary labels must match the logits")
        positive = labels * nn.log_sigmoid(inputs)
        if self.pos_weight is not None:
            positive = positive * self.pos_weight[...]
        negative = (1 - labels) * nn.log_sigmoid(-inputs)
        return self._weighted(-(positive + negative))


class CrossEntropyLoss(JaxLossComp[[Array, Array]]):
    """Cross entropy over Torch-style logits and index or probability labels."""

    def __init__(self, **kwargs: Unpack[CrossEntropyLossKwargs]) -> None:
        weight = kwargs.pop("weight", None)
        self.ignore_index = kwargs.pop("ignore_index", -100)
        self.label_smoothing = kwargs.pop("label_smoothing", 0.0)
        if not 0 <= self.label_smoothing <= 1:
            raise ValueError("Label smoothing must be in [0, 1]")
        super().__init__(**kwargs)
        self.weight = (
            None if weight is None else nnx.Variable(jnp.asarray(weight))
        )

    def __call__(self, inputs: Array, labels: Array) -> Array:
        class_axis = 0 if inputs.ndim == 1 else 1
        logits = jnp.moveaxis(inputs, class_axis, -1)
        classes = logits.shape[-1]
        log_probs = nn.log_softmax(logits)
        if self.weight is not None:
            weight = self.weight[...]
            if weight.shape != (classes,):
                raise ValueError("Class weights must match the logits")
            log_probs = log_probs * weight

        if jnp.issubdtype(labels.dtype, jnp.floating):
            values = self._probability_values(log_probs, labels, class_axis)
        else:
            values = self._index_values(log_probs, labels)
        return self._reduce(values, self.reporting_weight(labels))

    def _probability_values(
        self, log_probs: Array, labels: Array, class_axis: int
    ) -> Array:
        targets = jnp.moveaxis(labels, class_axis, -1)
        if targets.shape != log_probs.shape:
            raise ValueError("Probability labels must match the logits")
        targets = targets * (1 - self.label_smoothing) + (
            self.label_smoothing / targets.shape[-1]
        )
        return -jnp.sum(targets * log_probs, axis=-1)

    def _index_values(self, log_probs: Array, labels: Array) -> Array:
        if labels.shape != log_probs.shape[:-1]:
            raise ValueError("Class labels must match the non-class axes")
        ignored = labels == self.ignore_index
        in_range = (labels >= 0) & (labels < log_probs.shape[-1])
        indices = jnp.where(ignored | ~in_range, 0, labels)
        selected = jnp.take_along_axis(log_probs, indices[..., None], axis=-1)
        values = -selected[..., 0]
        if self.label_smoothing:
            values = (1 - self.label_smoothing) * values
            values -= self.label_smoothing * jnp.mean(log_probs, axis=-1)
        return jnp.where(ignored, 0, jnp.where(in_range, values, jnp.nan))

    def reporting_weight(self, labels: Array) -> Array | int:
        if jnp.issubdtype(labels.dtype, jnp.floating):
            class_axis = 0 if labels.ndim == 1 else 1
            return labels.size // labels.shape[class_axis]

        valid = labels != self.ignore_index
        if self.weight is None:
            return jnp.sum(valid)
        indices = jnp.where(valid, labels, 0)
        return jnp.sum(jnp.where(valid, self.weight[...][indices], 0))


_loss_comps: tuple[type[JaxLossComp], ...] = (
    MSELoss,
    L1Loss,
    SmoothL1Loss,
    HuberLoss,
    BCELoss,
    BCEWithLogitsLoss,
    CrossEntropyLoss,
)

loss_comp_map = ClassRegistry(
    "trainlib.backends.jax.components.loss",
    JaxLossComp,
    {camel_to_snake(cls.__name__): cls for cls in _loss_comps},
)
