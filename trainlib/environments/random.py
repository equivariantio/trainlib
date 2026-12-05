"""Toy resource provider for configuration examples."""

from functools import cached_property

from domainlib.source import SourceDescription
from domainlib.environment import Environment

from trainlib.datasets.memory import NumpyRandomXYDataset


class RandomXYEnvironment(Environment):
    """Expose a fixed-size random dataset, lazily created within a seeded run."""

    description = SourceDescription("random_xy", "2")

    def __init__(self, num_samples=4096, input_dim=4, output_dim=2):
        self.settings = dict(
            num_samples=num_samples, input_dim=input_dim, output_dim=output_dim
        )

    @cached_property
    def datasets(self):
        return {"regression": NumpyRandomXYDataset(**self.settings)}
