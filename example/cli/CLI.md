# Experiment CLI examples

`experiment` is the single CLI entry point, including for one model and one
seed. From the trainlib package directory in an installed environment:

```sh
# One MLP, SGD/MSE, one seed.
uv run trainlib experiment --parameters-file example/cli/run.toml

# Three MLP sizes with Adam/MSE over three seeds; everything inline.
uv run trainlib experiment --parameters-file example/cli/experiment.toml

# Two referenced run groups and a shared source description.
uv run trainlib experiment --parameters-file example/cli/factored.experiment.toml
```

Equivalent JSON files are provided. Use `python -m trainlib experiment` if
preferred. `--parameters-json` accepts inline JSON instead of a file.

The factored example keeps source dimensions in `domains/regression.*`, while
sample count and split fractions belong to the experiment's `observations`.
`groups/adam.*` and `groups/sgd.*` consume the named environment dataset
through TrainRun. Model dimensions are explicit in each group. [RUN_GROUPS.md](../../RUN_GROUPS.md) describes the reference,
environment-input and merge rules and their use with domainlib environment descriptions.

Domain files describe source/environment construction. Observation requests,
splits, `run_common`, `group_common`, summaries, and report component choices
belong to the experiment config. The loader does not extract experiment defaults
from a referenced domain file. The factored and expanded examples use this split
in both JSON and TOML.

## Single-run setup

`run.*` is an Experiment config with one group, a default variant, and seed 42.
It uses 2,048 RandomXYDataset examples, two input/target dimensions, and an MLP
with hidden widths `[32, 32]`. SGD uses learning rate 0.01, momentum 0.9, weight
decay 0.0001, and gradient-norm clipping at 1.0. MSE uses mean reduction.

The 50/25/25 split gives 1,024 training, 512 validation, and 512 test examples.
CPU execution, batches of 64, at most 300 epochs, and early stopping after 50
stagnant validation epochs are configured. Best-state restoration precedes fresh
final evaluation on all three splits. The test split is also an auxiliary
monitor during training; it does not select the checkpoint.

This random dataset has independent Gaussian inputs and targets. It exercises
the workflow rather than serving as a learnable regression benchmark. MSE near
the unit target variance is expected. The repeated examples also report MAE and
R² using RegressionMeasure/RegressionChannel.

## Outputs and repeated use

Experiments write an expanded manifest, managed attempts under `runs/`, and
summary plots/tables under `analysis/`. A training attempt contains the concrete
config, runtime paths, records, final scores, `state.pt`, and any requested
checkpoints/TensorBoard logs. Live output respects the reporter kwargs; `--quiet`
suppresses console/progress output. `--output` overrides the experiment root.

```sh
# Resume unchanged completed trials, or add seeds/variants/groups.
uv run trainlib experiment --parameters-file example/cli/factored.experiment.toml --resume

# Regenerate reports from recorded results; no training/inference.
uv run trainlib experiment --parameters-file example/cli/factored.experiment.toml --analyze
```

The reference paths in a factored config resolve relative to its file. Output
and runtime resource paths remain relative to the working directory.

To replay one saved training config from Python:

```python
import json
from pathlib import Path
from trainlib.cli.experiment import run

recipe = json.loads(Path("PATH/config.json").read_text())
run(
    {
        "output": "runs/replay",
        "seeds": [recipe["seed"]],
        "groups": {"replay": {"run": "train", "common": recipe}},
    }
)
```

The same mapping can be saved as JSON and passed to the CLI. Custom components
must be installed/registered; non-training groups select their own registered
Run class instead of `train`. Replay constructs fresh components with the same
settings; it does not load the previous trained checkpoint.

Python callers needing construction without execution can use
`TrainRun(recipe).construct()` directly to obtain Trainer and train arguments.
There is no separate `train`, `group`, or `--load-only` CLI path.

`expanded.experiment.toml` (or its JSON equivalent) demonstrates generic
Cartesian expansion via the same command. See [RUN_EXPANSION.md](../../note/RUN_EXPANSION.md).
