from typing import Any, TypedDict
from collections.abc import Callable, Iterable

from torch import Tensor
from torch.utils.data.sampler import Sampler

# supports parameter generators and dictionaries with per-group options
type TOParameters = Iterable[Tensor] | Iterable[dict[str, Any]]


class LoaderKwargs(TypedDict, total=False):
    batch_size: int | None
    shuffle: bool
    sampler: Sampler | Iterable | None
    batch_sampler: Sampler[list] | Iterable[list] | None
    num_workers: int
    collate_fn: Callable[[list], Any]
    pin_memory: bool
    drop_last: bool
    timeout: float
    worker_init_fn: Callable[[int], None]
    multiprocessing_context: object
    generator: object
    prefetch_factor: int
    persistent_workers: bool
    pin_memory_device: str
    in_order: bool
