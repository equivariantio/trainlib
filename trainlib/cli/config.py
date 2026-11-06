"""JSON/TOML experiment input and factored configuration references."""

import json
import tomllib
from typing import Any
from pathlib import Path
from argparse import ArgumentParser


def read_parameters(
    parameters_json: str | None = None,
    parameters_file: str | None = None,
) -> dict[str, Any]:
    """Read inline JSON or a JSON/TOML file; keep merge directives unresolved."""
    if (parameters_json is None) == (parameters_file is None):
        raise ValueError(
            "Provide exactly one of parameters_json or parameters_file"
        )

    try:
        parse = json.loads
        if parameters_json is not None:
            source = parameters_json
        elif parameters_file is not None:
            path = Path(parameters_file)
            source = path.read_text(encoding="utf-8")
            if path.suffix.lower() == ".toml":
                parse = tomllib.loads

        parameters = parse(source)
        # Keep the same portable value contract for both file formats.
        json.dumps(parameters, allow_nan=False)
    except (OSError, ValueError, TypeError) as error:
        raise ValueError(
            f"Cannot read JSON/TOML parameters: {error}"
        ) from error

    if not isinstance(parameters, dict):
        raise ValueError("Parameters must be a mapping")

    return parameters


def add_parameters(parser: ArgumentParser) -> None:
    """Add mutually exclusive inline JSON or JSON/TOML file arguments."""
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--parameters-json", help="Raw JSON configuration")
    source.add_argument(
        "--parameters-file", help="Path to JSON or TOML configuration"
    )


def read_reference(value: dict, base_dir: str | Path) -> dict[str, Any]:
    """Read an inline mapping or a file reference relative a base path.

    This function will expand ``file`` attributes in the provided ``value``
    mapping, expected to point to relative config files to be loaded. Chained
    file references are permitted and will be loaded recursively (with cycle
    detection, erroring if found). Other attributes in ``value`` are left
    alone; this function purely aims to sift through the provided
    config/mapping and load in the ``file`` references as native structures if
    present.
    """
    seen = set()
    while True:
        if not isinstance(value, dict):
            raise ValueError(
                "Configuration must be a mapping or file reference"
            )

        if "file" not in value:
            return value

        if (
            set(value) != {"file"}
            or not isinstance(value["file"], str)
            or not value["file"]
        ):
            raise ValueError(
                "A file reference must contain only a nonempty 'file'"
            )

        path = (Path(base_dir) / value["file"]).resolve()
        if path in seen:
            raise ValueError(f"Configuration reference cycle: {path}")

        seen.add(path)
        value = read_parameters(parameters_file=str(path))
        base_dir = path.parent
