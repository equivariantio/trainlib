"""Registered textual/tabular report processors."""

from trainlib.tabulator import Tabulator
from trainlib.registry import ClassRegistry

tabulator_map = ClassRegistry("trainlib.tabulators", Tabulator, {
    "tabulator": Tabulator,
})
