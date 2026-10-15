"""
Shared construction of run components from registered configuration objects
"""

from typing import Any
from dataclasses import fields
from collections.abc import Mapping

from trainlib.run import Run
from trainlib.runstore import RunSpec
from trainlib.losses import loss_map
from trainlib.datasets import dataset_map
from trainlib.estimators import estimator_map
from trainlib.optimizers import optimizer_map
from trainlib.dataloaders import dataloader_map
from trainlib.components.loss import loss_comp_map
from trainlib.components.optimizer import optimizer_comp_map


def get_cls_from_map(
    object_map: Mapping[str, type[Any]],
    object_name: str,
    object_str: str,
) -> type[Any]:
    """
    Look up a registered class, reporting the available names on failure.
    """

    try:
        return object_map[object_name]
    except KeyError as error:
        raise ValueError(
            f"Invalid {object_str} name '{object_name}', "
            f"must be one of {list(object_map)}"
        ) from error


def resolve_components(
    value: Any,
    component_map: Mapping[str, type[Any]],
    component_kind: str,
) -> Any:
    """
    Replace recognized config strings recursively with component classes.

    Other strings and values are preserved. Component names may occur under
    arbitrary constructor argument names or inside nested collections.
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


def _merge(
    defaults: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Merge nested configuration mappings without changing either source.
    """

    result = {name: _copy_config(value) for name, value in defaults.items()}
    for name, value in overrides.items():
        if (
            isinstance(value, Mapping)
            and isinstance(result.get(name), Mapping)
        ):
            result[name] = _merge(result[name], value)
        else:
            result[name] = _copy_config(value)
    return result


def _copy_config(value: Any) -> Any:
    """
    Copy configuration containers while retaining live component references.
    """

    if isinstance(value, Mapping):
        return {name: _copy_config(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_copy_config(item) for item in value)
    return value


class ConfigRunBuilder:
    """
    Build run components from the same registered objects used by the CLI.

    The supplied defaults are recursively merged with ``RunSpec.config``.
    External constructor arguments remain grouped under their ``*_kwargs``
    keys. ``trainer_kwargs`` and ``train_kwargs`` are translated to the direct
    argument fields of the returned Run, overriding constructed defaults.
    Live components and loaders supplied in Python are retained by reference.

    Seeding is left to the caller and should precede this construction. The
    returned run owns unbound objective components; the runner constructs a
    Trainer, which initializes their devices and bindings.
    """

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config = _copy_config(dict(config or {}))

    def __call__(self, spec: RunSpec) -> Run:
        config = _merge(self.config, spec.config or {})
        execution_keys = {
            "seed", "load_only", "reporter_kwargs"
        } & config.keys()
        if execution_keys:
            raise ValueError(
                "Run component configuration contains execution settings: "
                f"{sorted(execution_keys)}"
            )
        return self.build(**config)

    def build(
        self,
        *,
        estimator_name: str,
        optimizer_name: str,
        loss_name: str,
        dataset_name: str,
        dataloader_name: str,
        val_loss_name: str | None = None,
        estimator_kwargs: dict[str, Any] | None = None,
        optimizer_kwargs: dict[str, Any] | None = None,
        loss_kwargs: dict[str, Any] | None = None,
        val_loss_kwargs: dict[str, Any] | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
        dataset_split_fracs: dict[str, Any] | None = None,
        dataset_split_kwargs: dict[str, Any] | None = None,
        dataloader_kwargs: dict[str, Any] | None = None,
        trainer_kwargs: dict[str, Any] | None = None,
        train_kwargs: dict[str, Any] | None = None,
    ) -> Run:
        """
        Construct components and split loaders without constructing a Trainer.

        Training uses the configured loader policy. Evaluation loaders retain
        all examples, do not shuffle, and omit custom training samplers.
        """

        trainer_kwargs = dict(trainer_kwargs or {})
        train_kwargs = dict(train_kwargs or {})
        run_fields = {field.name for field in fields(Run)}
        for name, options in (
            ("Trainer construction", trainer_kwargs),
            ("training", train_kwargs),
        ):
            unsupported = options.keys() - run_fields
            if unsupported:
                raise ValueError(
                    f"Unsupported {name} settings: {sorted(unsupported)}"
                )

        estimator_cls = get_cls_from_map(
            estimator_map, estimator_name, "estimator"
        )
        optimizer_cls = get_cls_from_map(
            optimizer_map, optimizer_name, "optimizer"
        )
        loss_cls = get_cls_from_map(loss_map, loss_name, "loss")
        val_loss_cls = get_cls_from_map(
            loss_map, val_loss_name or loss_name, "validation loss"
        )
        dataset_cls = get_cls_from_map(dataset_map, dataset_name, "dataset")
        dataloader_cls = get_cls_from_map(
            dataloader_map, dataloader_name, "dataloader"
        )

        estimator = estimator_cls(**(estimator_kwargs or {}))
        optimizer = optimizer_cls(**resolve_components(
            optimizer_kwargs or {}, optimizer_comp_map, "optimizer component"
        ))
        loss_kwargs = loss_kwargs or {}
        loss = loss_cls(**resolve_components(
            loss_kwargs, loss_comp_map, "loss component"
        ))
        val_loss = None
        if val_loss_name is not None or val_loss_kwargs is not None:
            val_loss = val_loss_cls(**resolve_components(
                loss_kwargs if val_loss_kwargs is None else val_loss_kwargs,
                loss_comp_map,
                "loss component",
            ))

        dataset = dataset_cls(**(dataset_kwargs or {}))
        fractions = {"train": 1.0, "val": 0.0, "aux": []}
        unknown_splits = (dataset_split_fracs or {}).keys() - fractions.keys()
        if unknown_splits:
            raise ValueError(
                f"Unsupported dataset splits: {sorted(unknown_splits)}"
            )
        fractions.update(dataset_split_fracs or {})
        train_dataset, val_dataset, *aux_datasets = dataset.split(
            fracs=[fractions["train"], fractions["val"], *fractions["aux"]],
            **(dataset_split_kwargs or {}),
        )
        if not len(train_dataset):
            raise ValueError("Training split must contain samples")

        dataloader_kwargs = dataloader_kwargs or {}
        loaders = {
            "train": dataloader_cls(train_dataset, **dataloader_kwargs),
        }
        eval_kwargs = {
            name: value for name, value in dataloader_kwargs.items()
            if name not in {"sampler", "batch_sampler", "shuffle", "drop_last"}
        }
        eval_kwargs.update(shuffle=False, drop_last=False)
        evaluation_loaders = {
            "train": dataloader_cls(train_dataset, **eval_kwargs),
        }
        if len(val_dataset):
            loaders["val"] = dataloader_cls(val_dataset, **eval_kwargs)
            evaluation_loaders["val"] = loaders["val"]

        aux_loaders = [
            dataloader_cls(dataset, **eval_kwargs) for dataset in aux_datasets
        ]
        evaluation_loaders.update(
            (f"aux{index}", loader) for index, loader in enumerate(aux_loaders)
        )
        arguments = {
            "estimator": estimator,
            "optimizer": optimizer,
            "loss": loss,
            "val_loss": val_loss,
            "train_loader": loaders["train"],
            "val_loader": loaders.get("val"),
            "evaluation_loaders": evaluation_loaders,
            "aux_loaders": aux_loaders,
            **trainer_kwargs,
            **train_kwargs,
        }
        return Run(**arguments)
