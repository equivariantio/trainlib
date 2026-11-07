"""Manager constructs for collections of runs with the same type."""

from copy import deepcopy
from typing import Any
from pathlib import Path
from collections.abc import Mapping, Callable, Sequence

from domainlib.environments import construct_environment

from trainlib.run import Run, RunStore, RunConfig
from trainlib.record import RecordIndex
from trainlib.utils.config import merge_config
from trainlib.utils.console import ConsoleDisplay
from trainlib.utils.session import seed_all_backends, preserve_rng_state
from trainlib.utils.artifacts import read_json, write_json


class RunGroup[C: RunConfig]:
    """Base RunGroup class for managing groups of one run type.

    ``RunGroups`` primarily serve as a batch-aware bridge between individual
    ``Runs`` and ``Experiments``. To manage complexity, rather than passing
    variable ``Run`` types directly to experiment scopes, we instead require
    interaction through a managed ``RunGroup``. ``Experiments`` can therefore
    remain entirely independent of any ``Run`` specifics while wrapping
    several variants, and offload specialized batch execution, shape-specific
    run preparation, aggregation, plotting, and tabulation.

    By default, the execution entry simply iterates over individuals runs and
    executes them serially. When appropriate, this method can implement key
    functionality relevant for joint run execution, e.g., managing shared
    resources or parallelization.
    """

    def __init__(
        self,
        run_cls: type[Run[C]],
        variants: Mapping[str, C],
        *,
        common: C | None = None,
        seeds: Sequence[int] | None = None,
        build: Callable[[C], C] | None = None,
    ) -> None:
        if not isinstance(run_cls, type) or not issubclass(run_cls, Run):
            raise TypeError("Provide a Run subclass")

        if (
            not isinstance(variants, Mapping)
            or not variants
            or any(
                not isinstance(name, str)
                or not name
                or "/" in name
                or not isinstance(partial, Mapping)
                for name, partial in variants.items()
            )
        ):
            raise ValueError("Provide named variants without '/' in names")

        self.run_cls = run_cls
        self.variants = deepcopy(dict(variants))
        if common is not None and not isinstance(common, Mapping):
            raise TypeError("Common configuration must be a mapping")

        self.common = deepcopy(common or {})
        self.seeds = None if seeds is None else tuple(seeds)
        self.build = build

    def expand(
        self,
        name: str,
        seeds: Sequence[int],
        *,
        environment: dict | None = None,
        observations: Mapping[str, Any] | None = None,
    ) -> list[Run[C]]:
        """Create trials with serializable environment and observation inputs."""
        if not isinstance(name, str) or not name or "/" in name:
            raise ValueError("Provide a group name without '/' in it")

        seeds = tuple(seeds if self.seeds is None else self.seeds)
        if (
            not seeds
            or len(set(seeds)) != len(seeds)
            or any(
                type(seed) is not int or not 0 <= seed < 2**32
                for seed in seeds
            )
        ):
            raise ValueError("Provide distinct integer seeds in [0, 2**32)")

        common = merge_config({}, self.common)
        if environment is not None:
            common["environment"] = deepcopy(environment)
        if observations is not None:
            common["observations"] = deepcopy(dict(observations))
        runs = []
        for variant, partial in self.variants.items():
            for seed in seeds:
                fields = merge_config(common, partial)
                identity = {
                    "name": f"{name}/{variant}-{seed}",
                    "run_group": name,
                    "variant": f"{name}/{variant}",
                    "seed": seed,
                }
                if not isinstance(fields, dict):
                    raise ValueError("Run configuration must be a mapping")

                fields.update(identity)
                if self.build is not None:
                    fields = merge_config({}, self.build(fields))
                    if not isinstance(fields, dict):
                        raise ValueError("Built run must be a mapping")

                runs.append(self.run_cls({**fields, **identity}))

        return runs

    def execute(
        self,
        runs: Sequence[Run[C]],
        store: RunStore,
        *,
        output: ConsoleDisplay,
        write_run: Callable[[RecordIndex, Path], None],
        progress: bool = True,
        console: bool = True,
        continue_on_error: bool = False,
    ) -> dict[str, Any]:
        """Execute trials inside a supplied run store and display session.

        ``Experiment`` will invoke this method for each supplied run group
        during their execution. The ``store`` and ``output`` arguments allow
        for such an outer scope to specify where results from individual runs
        should be written and to receive status updates as runs complete.
        """
        completed, failures = [], {}
        for run in runs:
            spec = run.config
            run_key = store.run_key(spec)

            # skip the run config if it's already been completed
            if store.result(spec) is not None:
                completed.append(run_key)
                output.completed_scores(spec["name"], store.result(spec) or {})
                directory = store.attempt_directory(spec)

                # run result available so attempt directory must exist
                assert directory is not None

                metadata_path = directory / "progress.json"
                if metadata_path.exists():
                    metadata = read_json(metadata_path)
                else:
                    records_json = read_json(directory / "records.json")
                    records = records_json["records"]
                    epochs = [
                        r["epoch"] for r in records if r["session"] != "final"
                    ]
                    metadata = {"epochs": max(epochs, default=0)}

                output.restore_run(
                    spec["name"],
                    metadata["epochs"],
                    metadata.get("seconds"),
                )
                continue

            output.status(spec["name"], "running")
            try:
                with store.attempt(spec) as directory:
                    # seed globally once and restore RNG after env construction
                    seed_all_backends(spec["seed"])
                    with preserve_rng_state():
                        environment = construct_environment(
                            spec.get("environment")
                        )

                    records, scores = run.execute(
                        directory,
                        environment=environment,
                        observations=deepcopy(spec.get("observations", {})),
                        progress=progress,
                        console=console,
                        output=output,
                    )

                    store.save(directory, records, scores)
                    write_run(records, directory)

                    epoch_list = [
                        r.epoch for r in records if r.session != "final"
                    ]
                    epochs = max(epoch_list, default=0)

                    write_json(
                        directory / "progress.json",
                        {
                            "epochs": epochs,
                            "seconds": output.run_seconds(spec["name"]),
                        },
                    )
            except Exception as error:
                failures[run_key] = str(error)
                output.status(spec["name"], "failed")

                if console:
                    err_str = f"{spec['name']}: {error}"
                    output.message(err_str)

                if not continue_on_error:
                    raise
            else:
                completed.append(run_key)

                output.completed_scores(spec["name"], store.result(spec) or {})
                output.status(spec["name"], "done")

        return {"completed": completed, "failures": failures}
