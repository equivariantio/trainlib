"""Manager constructs for collections of runs with the same type."""

from copy import deepcopy
from typing import Any
from pathlib import Path
from collections.abc import Mapping, Callable, Sequence

from domainlib.environments import construct_environment

from trainlib.run import Run, RunStore, RunConfig
from trainlib.record import RecordIndex
from trainlib.utils.config import (
    merge_config,
    expansion_axes,
    expansion_name,
    apply_expansion,
    expansion_choices,
)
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
        variants: Mapping[str, C] | None = None,
        *,
        common: C | None = None,
        expand: Mapping[str, Sequence[Any]] | None = None,
        build: Callable[[C], C] | None = None,
    ) -> None:
        if not isinstance(run_cls, type) or not issubclass(run_cls, Run):
            raise TypeError("Provide a Run subclass")

        if variants is not None and expand is not None:
            raise ValueError(
                "A run group accepts variants or expand, not both"
            )
        self._implicit_variant = variants is None
        variants = {"default": {}} if variants is None else variants
        message = "Provide named variants without '/' in names"
        if not isinstance(variants, Mapping) or not variants:
            raise ValueError(message)

        for name, partial in variants.items():
            if not isinstance(name, str) or not name or "/" in name:
                raise ValueError(message)
            if not isinstance(partial, Mapping):
                raise ValueError(message)

        self.run_cls = run_cls
        self.variants = deepcopy(dict(variants))
        if common is not None and not isinstance(common, Mapping):
            raise TypeError("Common configuration must be a mapping")

        self.common = deepcopy(common or {})
        self.expansion = expansion_axes(expand)
        self.build = build

    def expand(
        self,
        name: str,
        expand: Mapping[str, Sequence[Any]] | None = None,
        *,
        common: Mapping[str, Any] | None = None,
        environment: dict | None = None,
        observations: Mapping[str, Any] | None = None,
    ) -> list[Run[C]]:
        """Create runs with serializable environment and observation inputs."""
        if not isinstance(name, str) or not name or "/" in name:
            raise ValueError("Provide a group name without '/' in it")

        global_axes = expansion_axes(expand)
        combined_axes = {"seed": [0]}
        combined_axes.update(global_axes)
        combined_axes.update(self.expansion)
        axes = expansion_axes(combined_axes)

        if common is not None and not isinstance(common, Mapping):
            raise TypeError("Common configuration must be a mapping")

        defaults = {}
        if environment is not None:
            defaults["environment"] = environment
        if observations is not None:
            defaults["observations"] = dict(observations)

        inherited = merge_config(defaults, common or {})
        common = merge_config(inherited, self.common)

        runs, names = [], set()
        for variant, partial in self.variants.items():
            base = merge_config(common, partial)
            if not isinstance(base, dict):
                raise ValueError("Run configuration must be a mapping")

            for choices in expansion_choices(axes):
                fields = apply_expansion(base, choices)
                seed = fields["seed"]
                label = expansion_name(
                    None if self._implicit_variant else variant, choices, axes
                )
                run_name = f"{name}/{label}-{seed}"
                identity = {
                    "name": run_name,
                    "run_group": name,
                    "variant": f"{name}/{label}",
                    "seed": seed,
                    "factors": choices,
                }
                if run_name in names:
                    raise ValueError(f"Duplicate expanded run: {run_name}")

                names.add(run_name)
                fields.update(deepcopy(identity))
                if self.build is not None:
                    built_fields = self.build(fields)
                    fields = merge_config({}, built_fields)
                    if not isinstance(fields, dict):
                        raise ValueError("Built run must be a mapping")

                run_config = apply_expansion(fields, choices)
                run_config.update(deepcopy(identity))
                run = self.run_cls(run_config)
                runs.append(run)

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
