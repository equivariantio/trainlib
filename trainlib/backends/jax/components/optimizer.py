"""Optax transformations/optimizers registered for run configurations."""

from optax import sgd as SGD
from optax import adam as Adam
from optax import adamw as AdamW

from trainlib.utils.text import camel_to_snake

_optimizer_comps = (Adam, AdamW, SGD)

optimizer_comp_map = {
    camel_to_snake(cls.__name__): cls for cls in _optimizer_comps
}
