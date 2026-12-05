"""Registered reporters.

Note: as is, this map is vacuous containing just the single base Reporter. We
nevertheless observe the usual subpackage registry pattern for the sake of
consistency (and future Reporter extensions).
"""

from trainlib.registry import ClassRegistry
from trainlib.reporter import Reporter
from trainlib.utils.text import camel_to_snake

_reporters: list[type[Reporter]] = [Reporter]

reporter_map: ClassRegistry[Reporter] = ClassRegistry(
    "trainlib.reporters",
    Reporter,
    {
        camel_to_snake(_reporter.__name__): _reporter
        for _reporter in _reporters
    },
)
