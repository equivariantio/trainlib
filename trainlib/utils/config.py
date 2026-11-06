"""Composition of configuration values before object construction."""

from copy import deepcopy
from typing import Any
from collections.abc import Mapping


def merge_config(base: Any, override: Any) -> Any:
    """Recursively merge mappings into an independent configuration value.

    This helper powers the common + run group machinery for conveniently
    building collections of runs from an experiment config. The provided
    ``base`` represents a set of initial option values, and ``override``
    contains the run-specific settings we want to merge into ``base``. Lists,
    tuples, scalars, and ``None`` are all treated as hard overrides that
    replace base values directly. Mappings recurse, except when the sole key is
    ``$replace``, in which case we use its payload directly (that's the
    dedicated keyword for mapping overrides). If an override mapping is empty,
    all keys from the base are inherited. To quickly demonstrate the cases
    here:

    .. code-block:: python

        # base
        {
            "scalar": 1,
            "list": [1, 2, 3],
            "mapping": {
                "a": 1,
                "b": 2,
            },
        }

        # override
        {
            "scalar": 10,
            "list": [10, 20],
            "mapping": {
                "a": 10,
            },
        }

        # merge produces
        {
            "scalar": 10,
            "list": [10, 20],
            "mapping": {
                "a": 10,
                "b": 2,
            },
        }

    If my mapping override was empty in the example:

    .. code-block:: python

        # override
        {
            "scalar": 10,
            "list": [10,20],
            "mapping: {}
        }

        # merge produces
        {
            "scalar": 10,
            "list": [10,20],
            "mapping: {
                "a": 1,
                "b": 2,
            },
        }

    all of the base items are inherited. So empty mappings don't "unset" the
    base; you have to actually use ``$replace`` if you want that:

    .. code-block:: python

        # override
        {
            "scalar": 10,
            "list": [10,20],
            "mapping: {
                "$replace": {}
            }
        }

        # merge produces
        {
            "scalar": 10,
            "list": [10,20],
            "mapping: {}
        }

    The only other special keyword is ``$none``, which allows for clearly
    indicating (in both JSON and TOML) when an option should be set/replaced
    with a proper ``None`` (TOML doesn't have a reserved ``null``-like keyword
    so we need something unequivocal here). For instance:

    .. code-block:: python

        # override
        {
            "scalar": 10,
            "list": [10,20],
            "mapping: {
                "$none": true
            }
        }

        # merge produces
        {
            "scalar": 10,
            "list": [10,20],
            "mapping: None
        }
    """
    if isinstance(override, Mapping):
        if set(override) == {"$none"}:
            if override["$none"] is not True:
                raise ValueError("$none requires true")
            return None

        if set(override) == {"$replace"}:
            return merge_config(None, override["$replace"])

        if isinstance(base, Mapping) and set(base) in (
            {"$replace"},
            {"$none"},
        ):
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


def bind_config(
    bindings: Mapping[str, str], inputs: Mapping[str, Any]
) -> dict[str, Any]:
    """Copy named input fragments into selected run fields.

    This is a helper function that resolves dotted mapping key-value pairs in
    ``bindings`` to a structured field and reference from ``inputs``,
    respectively. For example:

    ```
    # input objects
    bindings = {
        "data.dataset.kwargs.count": "observations.count",
    }
    inputs = {
        "observations": {
            "counts": N,
        },
    }

    # returned mapping
    result = {
        "data": {
            "dataset": {
                "kwargs": {"counts": N},
            },
        },
    }
    ```

    The keys in ``bindings`` provide a (possibly nested) reference for the key
    in the final mapping, while its values point to the (possibly nested) items
    in ``inputs`` that should assigned.
    """
    if any(
        not isinstance(path, str) or not all(path.split("."))
        for pair in bindings.items()
        for path in pair
    ):
        raise ValueError("Bindings require nonempty dotted mapping paths")

    result = {}
    for target, source in sorted(bindings.items()):
        value = inputs
        for key in source.split("."):
            if not isinstance(value, Mapping) or key not in value:
                raise ValueError(f"Missing experiment input: {source}")
            value = value[key]

        destination = result
        keys = target.split(".")
        for key in keys[:-1]:
            destination = destination.setdefault(key, {})
            if not isinstance(destination, dict):
                raise ValueError(f"Conflicting binding target: {target}")

        destination[keys[-1]] = deepcopy(value)

    return result
