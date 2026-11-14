"""Registered strategies for executing collections of runs."""

from trainlib.registry import ClassRegistry
from trainlib.run_group import RunGroup
from trainlib.run_groups.multiprocessing import MultiprocessingRunGroup

run_group_map = ClassRegistry(
    "trainlib.run_groups",
    RunGroup,
    {
        "serial": RunGroup,
        "multiprocessing": MultiprocessingRunGroup,
    },
)
