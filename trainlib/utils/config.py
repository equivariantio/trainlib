"""Composition of configuration values before object construction."""

from copy import deepcopy
from typing import Any
from collections.abc import Mapping


def merge_config(base: Any, override: Any) -> Any:
    """Recursively merge mappings into an independent configuration value.

    Lists, tuples, scalars and None replace inherited values. A mapping whose
    sole key is $replace discards the inherited value and resolves its payload
    instead. Empty ordinary mappings inherit existing keys; {$replace: {}}
    clears them. Directives are resolved even inside replacement sequences.
    Mappings containing $replace alongside other keys are ordinary data.
    Component names have no special merge semantics.
    A sole-key {$none: true} mapping resolves to None in either input format.
    """
    if isinstance(override, Mapping):
        if set(override) == {"$none"}:
            if override["$none"] is not True:
                raise ValueError("$none requires true")
            return None
        if set(override) == {"$replace"}:
            return merge_config(None, override["$replace"])
        if isinstance(base, Mapping) and set(base) in ({"$replace"}, {"$none"}):
            base = merge_config(None, base)

        result = (
            {key: merge_config(None, value) for key, value in base.items()}
            if isinstance(base, Mapping)
            else {}
        )
        for key, value in override.items():
            result[key] = merge_config(result.get(key), value)

        return result

    if isinstance(override, (list, tuple)):
        return type(override)(merge_config(None, value) for value in override)

    return deepcopy(override)
