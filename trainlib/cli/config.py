"""
JSON input shared by the training and experiment commands.
"""

import json
from typing import Any
from pathlib import Path
from argparse import ArgumentParser


def read_parameters(
    parameters_json: str | None = None,
    parameters_file: str | None = None,
) -> dict[str, Any]:
    """
    Read exactly one JSON object, either inline or from a file.
    """

    if (parameters_json is None) == (parameters_file is None):
        raise ValueError(
            "Provide exactly one of parameters_json or parameters_file"
        )

    try:
        if parameters_json is not None:
            source = parameters_json
        elif parameters_file is not None:
            source = Path(parameters_file).read_text(encoding="utf-8")

        parameters = json.loads(source)
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read JSON parameters: {error}") from error

    if not isinstance(parameters, dict):
        raise ValueError("Parameters must be a JSON object")

    return parameters


def add_parameters(parser: ArgumentParser) -> None:
    """
    Add mutually exclusive JSON input arguments to a command.
    """

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--parameters-json", help="Raw JSON configuration")
    source.add_argument("--parameters-file", help="Path to JSON configuration")
