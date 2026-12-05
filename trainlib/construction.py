"""Component construction from registered config objects."""

from typing import Any
from collections.abc import Mapping, Callable

from trainlib.run import Component


def get_cls_from_map[T](
    object_map: Mapping[str, T],
    object_name: str,
    object_str: str,
) -> T:
    """Look up a registered class and report issues on key failures."""
    try:
        return object_map[object_name]
    except KeyError as error:
        raise ValueError(
            f"Invalid {object_str} name '{object_name}', "
            f"must be one of {list(object_map)}"
        ) from error


def resolve_components(
    value: Any,
    component_map: Mapping[str, Callable[..., Any]],
    component_kind: str,
) -> Any:
    """Replace recognized config strings recursively with component classes.

    This method vastly simplifies construction when we need to refer to many
    object names in a nested config, at the risk of possibly clashing arguments
    with component names. The provided component map should therefore be chosen
    selectively so as to only yield object references that are expected of
    possible ``value`` contents. Strings and values that don't match registry
    items are left as they are.
    """
    if isinstance(value, str) and value in component_map:
        return get_cls_from_map(component_map, value, component_kind)

    if isinstance(value, Mapping):
        return {
            key: resolve_components(item, component_map, component_kind)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return type(value)(
            resolve_components(item, component_map, component_kind)
            for item in value
        )

    return value


def _prepare_component(
    description: Any,
    registry: Mapping[str, Callable[..., Any]],
    kind: str,
) -> None:
    """Validate and prepare a component config and fill its optional kwargs."""
    if not isinstance(description, dict) or not isinstance(
        description.get("name"), str
    ):
        raise ValueError(f"Provide a named {kind} description")

    if description.keys() - {"name", "kwargs"}:
        raise ValueError(f"Unknown {kind} description fields")

    description.setdefault("kwargs", {})
    if not isinstance(description["kwargs"], dict):
        raise ValueError(f"{kind} kwargs must be a mapping")

    get_cls_from_map(registry, description["name"], kind)


def construct_component(
    component: Component,
    registry: Mapping[str, Callable[..., Any]],
    kind: str,
    component_map: Mapping[str, Callable[..., Any]] | None = None,
    **extra: Any,
) -> Any:
    """Instantiate a registered component with optional dependencies."""
    cls = get_cls_from_map(registry, component["name"], kind)
    kwargs = component.get("kwargs", {})
    if component_map is not None:
        kwargs = resolve_components(kwargs, component_map, kind)

    return cls(**{**kwargs, **extra})
