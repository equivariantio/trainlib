"""
Base class for trainable models

Development note

I'd rather lay out bare args and kwargs in the estimator methods, but the
allowed variance in subclasses makes this difficult. To ease the pain of typing
coordination with datasets, `forward()` / `metrics()` specify their
arguments through a TypedDict. This makes those signatures more portable, and
can bound type variables in other places.

In theory, even the single tensor input base currently in place could be
relaxed given the allowed variability in dataset / dataloader outputs. The
default collate function in the PyTorch `DataLoader` source leaves types like
strings and bytes unchanged, so not all kinds of data are batched into a
`Sequence`, let alone a tensor. Nevertheless, estimators are `nn.Module`
derivatives, so it's at minimum a safe assumption we'll need at least one
tensor (or *should* have one).

Update: the aforementioned relaxation has been made, mostly for the sake of
cleanliness and the fact that `nn.Module` itself does not presuppose the number
of inputs or their types going into methods like `forward`. So an empty
`EstimatorKwargs` is suitable here, and allows us to convey the need for common
argument structure across methods without having any initial argument
requirement.

Awaiting PEP 827

Note the general type checker complaints about using `Unpack` without a
`TypedDict` across the `Estimator` base and derived classes elsewhere in the
package. This is because we're attempting to use `Unpack[Kw]` where `Kw` is a
type variable bound by a `TypedDict` (i.e., `Kw: TypedDict`) rather than a
direct reference to a `TypedDict`. For our purposes, this may as well be what's
taking place but is not yet a formally supported typing mechanism. PEP 827
specifically lays out a plan that accounts for this usage pattern, and `Unpack`
with type variables is mentioned as a fairly minimal change in [this
section][1]. So in the hope this is eventually integrated, and given the
conceptual clarity of this pattern for the `Estimator` and `Trainer` workflows,
we keep this approach as is.

[1]: https://peps.python.org/pep-0827/?utm_source=chatgpt.com#unpack-of-typevars-for-kwargs
"""

import logging
from abc import ABCMeta, abstractmethod
from typing import Any, Unpack, override
from collections.abc import Mapping

from torch import nn, Tensor
from torch.utils.tensorboard import SummaryWriter

from trainlib.objective import (
    ObjectiveKwargs,
    SupervisedObjectiveKwargs,
    UnsupervisedObjectiveKwargs,
)

logger: logging.Logger = logging.getLogger(__name__)

type EstimatorOutput = Tensor | tuple[Any, ...] | Mapping[str, Any]


class Estimator[Kw: ObjectiveKwargs](nn.Module, metaclass=ABCMeta):
    """
    Estimator base class.

    Note the flexibility afforded to the signatures of `forward()`, `loss()`,
    and `metrics()` methods, which should generally have identical sets of
    arguments in inheriting classes. The base class is generic to a type `Kw`,
    which should be a `TypedDict` for inheriting classes, bound by the
    barebones `EstimatorKwargs`, that reflects the keyword argument structure
    for these methods.

    For instance, in a sequence prediction model with labels and masking, you
    might have something like:

    .. code-block:: python

        class PredictorKwargs(EstimatorKwargs):
            inputs: Tensor
            labels: list[Tensor]
            lengths: Tensor
            mask: Tensor


        class SequencePredictor[Kw: PredictorKwargs](Estimator[Kw]):
            def forward(
                self,
                **kwargs: Unpack[PredictorKwargs],
            ) -> tuple[Tensor, ...]: ...

            def loss(
                self,
                **kwargs: Unpack[PredictorKwargs],
            ) -> Generator[Tensor]: ...

            def metrics(
                self,
                **kwargs: Unpack[PredictorKwargs],
            ) -> dict[str, float]: ...

    While `loss` and `metrics` should leverage the full set of keyword
    arguments, `forward` may not (e.g., in the example above, it shouldn't use
    `labels`).

    Subclasses of `SequencePredictor` should then be generic over subtypes of
    `PredictorKwargs`, at least *structural subtypes* (that is, they need to
    reflect at least the same base set of attributes but don't strictly need to
    be nominally inherited, although *that is encouraged*).

    Note that, while the `Kw` type allows us to express the common signature
    structure across several methods, being generic over kwarg structure also
    allows subclasses to formally extend signature requirements for these
    methods without violating supertype-subtype substitutability. In other
    words, `Estimator` subclasses may leverage structural subtypes of
    `EstimatorKwargs` in their rebound generic having new attributes that don't
    strictly need `NotRequired` shrouding around their types. This encourages
    workflows to be built in a way that decouples models from even the
    *structure* of the data they operate on, allowing us to remain generic in
    kwargs types for any `Estimator` type upper bound we may want to impose
    (the `Trainer` is the primary example of such a generic pipe; we need to be
    able to type the data going into the core estimator and how it gets passed
    around internal methods).
    """

    @override
    @abstractmethod
    def forward(
        self,
        **kwargs: Unpack[Kw],
    ) -> tuple[Tensor, ...]:
        """
        Model forward pass. External Loss objects select the relevant tensor
        from a tensor, output tuple, or named output mapping.
        """
        ...

    def metrics(
        self,
        **kwargs: Unpack[Kw],
    ) -> dict[str, float]:
        """
        Compute metrics for the given input.
        """
        return {}

    def epoch_step(self) -> None:
        """
        Step epoch-dependent model state.

        This method should not include optimization of primary model
        parameters; that should be left to external optimizers. Instead, this
        method should step forward things like internal hyperparameter
        schedules in accordance with the expected call rate (e.g., every
        epoch).
        """
        return None

    def epoch_write(
        self,
        writer: SummaryWriter,
        step: int | None = None,
        group: str | None = None,
        **kwargs: Unpack[Kw],
    ) -> None:
        """
        Write epoch-dependent Tensorboard items.

        If implemented, this should supplement that which is provided in
        ``metrics()``. Tensors provided as ``input`` should include raw
        training/validation data; examples include writing raw embeddings,
        canonical visualizations of the samples (e.g., previewing images), etc.

        Parameters:
            input: batch of tensors from the current epoch
            writer: tensorboard writer instance
            step: current step in the optimization loop
            val: whether input is a validation sample
        """
        return None

    def log_arch(self) -> None:
        """
        Log Estimator architecture details.
        """

        logger.info(f"> Estimator :: {self.__class__.__name__}")

        num_params = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        logger.info(f"| > # model parameters: {num_params}")


class UnsupervisedEstimator[Kw: UnsupervisedObjectiveKwargs[Tensor]](
    Estimator[Kw]
): ...


class SupervisedEstimator[Kw: SupervisedObjectiveKwargs[Tensor, Tensor]](
    Estimator[Kw]
): ...
