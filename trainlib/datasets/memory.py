from typing import Unpack

import torch
from torch import Tensor
from domainlib.domain import SequenceDomain
from torch.utils.data import TensorDataset
from domainlib.dataset import TupleDataset, DatasetKwargs


class RandomXYDataset(TupleDataset[Tensor]):
    def __init__(
        self,
        num_samples: int,
        input_dim: int,
        output_dim: int,
        **kwargs: Unpack[DatasetKwargs],
    ) -> None:
        """Simple supervised randomly generated in-memory dataset.

        Note that the primary purpose of this dataset is positional rather than
        functional. It can be used as a toy setup for sample run demos, but it
        serves as one concrete definition to use in the package-provided
        dataset registry. Other entries there should be externally supplied
        via the plugin ecosystem and build on the ``domainlib.Dataset`` base.
        """
        domain = SequenceDomain[tuple[Tensor, Tensor]](
            TensorDataset(
                torch.randn((num_samples, input_dim)),
                torch.randn((num_samples, output_dim)),
            ),
        )

        super().__init__(domain, **kwargs)
