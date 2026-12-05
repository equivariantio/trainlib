"""Optional training backends."""

from importlib.util import find_spec


def require_backend(extra: str, *modules: str) -> None:
    """Point configured runs to the extra for their missing dependencies."""
    missing = [name for name in modules if find_spec(name) is None]
    if missing:
        names = ", ".join(missing)
        raise ModuleNotFoundError(
            f"Missing backend dependencies: {names}. "
            f"Install 'trainlib[{extra}]' to use this run."
        )
