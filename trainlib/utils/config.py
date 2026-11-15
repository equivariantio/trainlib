"""Composition of configuration values before object construction."""

import json
from copy import deepcopy
from typing import Any
from itertools import product
from collections.abc import Mapping, Iterator, Sequence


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
        override_keys = set(override)
        if override_keys == {"$none"}:
            if override["$none"] is not True:
                raise ValueError("$none requires true")
            return None

        if override_keys == {"$replace"}:
            return merge_config(None, override["$replace"])

        directive_keys = ({"$replace"}, {"$none"})
        if isinstance(base, Mapping) and set(base) in directive_keys:
            base = merge_config(None, base)

        result = {}
        if isinstance(base, Mapping):
            for key, value in base.items():
                result[key] = merge_config(None, value)
        for key, value in override.items():
            result[key] = merge_config(result.get(key), value)

        return result

    if isinstance(override, (list, tuple)):
        resolved_items = (merge_config(None, value) for value in override)
        return type(override)(resolved_items)

    return deepcopy(override)


def expansion_axes(axes: Mapping[str, Any] | None) -> dict[str, list[Any]]:
    """Validate explicit dotted-path axes for expansion."""
    if axes is None:
        return {}

    if not isinstance(axes, Mapping):
        raise TypeError("Expansion must map field paths to choices")

    result = {}
    reserved = {
        "name",
        "run_group",
        "variant",
        "base_variant",
        "run_type",
        "factors",
    }
    for path, choices in axes.items():
        if not isinstance(path, str) or not path:
            raise ValueError(f"Invalid expansion path: {path!r}")

        parts = path.split(".")
        invalid_parts = any(not part or part.startswith("$") for part in parts)
        reserved_root = parts[0] in reserved
        nested_seed = path.startswith("seed.")
        if invalid_parts or reserved_root or nested_seed:
            raise ValueError(f"Invalid expansion path: {path!r}")

        sequence_choices = isinstance(choices, Sequence) and not isinstance(
            choices, (str, bytes)
        )
        if not sequence_choices or not choices:
            raise ValueError(f"Expansion axis {path!r} needs nonempty choices")

        try:
            choice_list = list(choices)
            serialized = json.dumps(choice_list, allow_nan=False)
            values = json.loads(serialized)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Expansion axis {path!r} must be JSON-compatible"
            ) from error

        choice_keys = [json.dumps(value, sort_keys=True) for value in values]
        if len(choice_keys) != len(set(choice_keys)):
            raise ValueError(f"Duplicate choices for expansion axis {path!r}")

        if path == "seed":
            for value in values:
                if type(value) is not int or not 0 <= value < 2**32:
                    raise ValueError(
                        "Provide distinct integer seeds in [0, 2**32)"
                    )

        result[path] = values

    paths = sorted(result)
    for i, path in enumerate(paths):
        prefix = path + "."
        later_paths = paths[i + 1 :]
        if any(other.startswith(prefix) for other in later_paths):
            raise ValueError(f"Overlapping expansion paths at {path!r}")

    return {path: result[path] for path in paths}


def expansion_choices(
    axes: Mapping[str, list[Any]],
) -> Iterator[dict[str, Any]]:
    """Yield deterministic Cartesian selections of validated expansion axes."""
    combinations = product(*axes.values())
    for values in combinations:
        choices = dict(zip(axes, values, strict=True))
        yield deepcopy(choices)


def apply_expansion(
    config: Mapping[str, Any], choices: Mapping[str, Any]
) -> dict[str, Any]:
    """Assign axis values after common/variant merging."""
    result = deepcopy(dict(config))
    for path, value in choices.items():
        parts = path.split(".")
        target = result
        for part in parts[:-1]:
            target = target.setdefault(part, {})
            if not isinstance(target, dict):
                raise ValueError(
                    f"Expansion path {path!r} crosses a non-mapping"
                )

        field = parts[-1]
        target[field] = merge_config(None, value)

    return result


def expansion_name(
    variant: str | None,
    choices: Mapping[str, Any],
    axes: Mapping[str, Sequence[Any]],
) -> str:
    """Produce a name for a run expansion using provided factors."""
    coordinates = []
    for path, value in sorted(choices.items()):
        if path == "seed":
            continue

        serialized = json.dumps(value, sort_keys=True)
        values = [json.dumps(item, sort_keys=True) for item in axes[path]]
        coordinates.append(str(values.index(serialized)))

    if not coordinates:
        return "default" if variant is None else variant

    prefix = "expand" if variant is None else f"{variant}-expand"
    return f"{prefix}-{'-'.join(coordinates)}"
