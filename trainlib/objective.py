"""
Object attribute hierarchy.

These attributes generalize core named requirements for signatures across
Estimator, Loss, Optimizer, and Datasets/Dataloaders. This allows fundamental
objective-bound pipelines (e.g., the training scheme provided by ``Trainer``)
to easily compose these operations without tons of construct-to-construct data
transforms. Ideally, when dealing with external object references (could be
dataset/loss/optimizer/etc), the corresponding wrapper classes can internally
handle the single transform from the declared objective attributes to differing
parameters.

Historical development note: previously, most of this structure was defined
with estimators as ``EstimatorKwargs``. These attributes were passed around to
several objects, and this made quite a bit of sense when losses and optimizers
were initialized within the scope of estimators. With these core objective
constructs now decoupled from the ``Estimator`` class, roughly the same notion
of attributes remains relevant, but is no longer canonically tied to
estimators. Reframing this separately as "objective attributes" makes this more
clearly global and its inter-object utility obvious as it ties signatures
together.
"""

from typing import TypedDict


class ObjectiveKwargs(TypedDict):
    """
    Base nominal type for objective attributes.
    """

    ...


class UnsupervisedObjectiveKwargs[I](ObjectiveKwargs):
    inputs: I


class SupervisedObjectiveKwargs[I, L](UnsupervisedObjectiveKwargs[I]):
    inputs: I
    labels: L

class AuxiliaryObjectiveKwargs[I, L, A](SupervisedObjectiveKwargs[I, L]):
    inputs: I
    labels: L
    auxiliary: A
