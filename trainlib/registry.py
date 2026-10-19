"""
Named classes supplied by trainlib and installed extension packages.
"""

from inspect import isabstract
from functools import cached_property
from collections.abc import Mapping, Iterator, MutableMapping
from importlib.metadata import EntryPoint, entry_points


class ClassRegistry[T](MutableMapping[str, type[T]]):
    """
    Class mapping with lazy loading from a Python entry-point group.

    Metadata is discovered on first access; only requested classes are loaded.
    Names must be unique across local definitions and installed distributions.
    Start a new process after installing or changing entry-point metadata.
    """

    def __init__(
        self,
        group: str,
        base: type[T],
        classes: Mapping[str, type[T]],
    ) -> None:
        self.group = group
        self.base = base
        self._classes = dict(classes)
        self._loaded: dict[str, type[T]] = {}

    @cached_property
    def _plugins(self) -> dict[str, list[EntryPoint]]:
        plugins: dict[str, list[EntryPoint]] = {}
        for entry in entry_points(group=self.group):
            plugins.setdefault(entry.name, []).append(entry)

        return plugins

    def __getitem__(self, name: str) -> type[T]:
        entries = self._plugins.get(name, [])
        if len(entries) > 1 or (entries and name in self._classes):
            providers = [
                f"{entry.dist.name if entry.dist else 'unknown'}:{entry.value}"
                for entry in entries
            ]

            if name in self._classes:
                providers.insert(0, "local registry")
            raise ValueError(
                f"Duplicate {self.group} name {name!r}: {', '.join(providers)}"
            )

        if name in self._classes:
            return self._classes[name]
        if not entries:
            raise KeyError(name)

        if name not in self._loaded:
            entry = entries[0]
            try:
                cls = entry.load()
            except Exception as error:
                raise ImportError(
                    f"Cannot load {self.group} plugin {name!r} ({entry.value})"
                ) from error
            self._validate(cls)
            self._loaded[name] = cls

        return self._loaded[name]

    def _validate(self, cls: type[T]) -> None:
        if (
            not isinstance(cls, type)
            or not issubclass(cls, self.base)
            or isabstract(cls)
        ):
            raise TypeError(
                f"{self.group} requires a concrete "
                f"{self.base.__name__} subclass"
            )

    def __setitem__(self, name: str, cls: type[T]) -> None:
        self._validate(cls)
        if name in self and self[name] is not cls:
            raise ValueError(f"Duplicate {self.group} name {name!r}")
        if name not in self._plugins:
            self._classes[name] = cls

    def __delitem__(self, name: str) -> None:
        if name not in self:
            raise KeyError(name)

        self._classes.pop(name, None)
        self._loaded.pop(name, None)
        self._plugins.pop(name, None)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and (
            name in self._classes or name in self._plugins
        )

    def __iter__(self) -> Iterator[str]:
        return iter(dict.fromkeys((*self._classes, *sorted(self._plugins))))

    def __len__(self) -> int:
        return len(self._classes.keys() | self._plugins.keys())
