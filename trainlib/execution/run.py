"""Seeded execution and progress artifacts for runs."""

from copy import deepcopy
from pathlib import Path

from domainlib.environments import construct_environment

from trainlib.run import Run, Scores
from trainlib.record import RecordIndex, ReportIndex
from trainlib.utils.session import seed_host
from trainlib.console.output import RunOutput
from trainlib.utils.artifacts import write_json


def execute_run(
    run: Run,
    directory: Path,
    output: RunOutput,
    *,
    progress: bool,
    console: bool,
) -> tuple[RecordIndex, Scores]:
    """Construct a domainlib environment and execute the provided Run."""
    spec = run.config
    seed = spec["seed"]
    seed_host(seed)
    run.seed_backend(seed)
    environment = None
    if (description := spec.get("environment")) is not None:
        with run.preserve_rng_state():
            environment = construct_environment(dict(description))

    return run.execute(
        directory,
        environment=environment,
        observations=deepcopy(spec.get("observations", {})),
        progress=progress,
        console=console,
        output=output,
    )


def write_progress(
    directory: Path,
    records: RecordIndex,
    seconds: float | None,
    window: tuple[float, float] | None,
) -> None:
    """Save completed epochs and the run attempt's execution interval."""
    epochs = (
        records.epochs
        if isinstance(records, ReportIndex)
        else max((r.epoch for r in records if r.session != "final"), default=0)
    )
    write_json(
        directory / "progress.json",
        {
            "epochs": epochs,
            "seconds": seconds,
            "window": window,
        },
    )
