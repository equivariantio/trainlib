"""Registered textual/tabular report processors."""

from trainlib.registry import ClassRegistry
from trainlib.tabulator import Tabulator

tabulator_map = ClassRegistry(
    "trainlib.tabulators",
    Tabulator,
    {
        "tabulator": Tabulator,
    },
)
