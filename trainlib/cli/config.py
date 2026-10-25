"""JSON/TOML input shared by the training and experiment commands."""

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
