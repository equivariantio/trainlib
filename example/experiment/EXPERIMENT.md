# JSON experiment example

From the trainlib package directory, with dependencies installed:

```sh
uv run --extra torch python -m trainlib experiment --parameters-file example/cli/experiment.json
```

This runs three built-in MLP sizes over three seeds, using Adam and MSE, and
records MSE, MAE and R² through the built-in RegressionMeasure. There are no
custom classes, registry additions, build functions, or plotting callbacks.
The models use hidden widths `[8]`, `[32, 32]`, and `[64, 64, 32]`.

The data is the existing RandomXYDataset: 2,048 examples with independent random
four-dimensional inputs and two-dimensional targets. This demonstrates the experiment workflow,
not a learnable regression benchmark. Data and split membership match across
models within each seed. The 1,024/512/512 train/validation/test split uses
validation for checkpoint selection and test only for final evaluation.
The Python repeated regression example remains the learnable sinusoidal demo.

## Configuration

[`experiment.json`](../cli/experiment.json) and its TOML equivalent use one
`training` RunGroup. Its `run="torch_train"` selects TorchTrainRun. `common` supplies
components and execution settings, and `variants` supplies three architecture
overrides. The experiment's `expand.seed` choices expand each variant into three trials, such
as `training/mlp-small-1`.

Common and variant settings merge recursively. Lists replace in full, and
`{"$replace": value}` replaces a mapping explicitly. The group assigns trial
identity after composition. Experiment handles the output root, shared seed
schedule, metadata, comparisons, and summary settings.

For separate group and domain files, use
[`factored.experiment.toml`](../cli/factored.experiment.toml) or its JSON
counterpart. It references Adam and SGD group configs, with an environment dataset and experiment-level sample selection/splits. See
[RUN_GROUPS.md](../../note/RUN_GROUPS.md) for the complete config contract. Both
examples use the same `experiment` CLI; single trials use that entry point too.

`common.measures` maps each recording channel to a Measure config. This
example binds `regression_channel` to the built-in `regression_measure`.
`trainlib.channels.channel_map` supplies classes such as `regression_channel`
(`RegressionChannel`) used to select and decode saved observations. The stored
record name remains `regression`. Custom workflows can register their own
class there before invoking the command, or pass channel classes directly
to the Python Experiment interface. No channel constructors are called.

The experiment input file is distinct from the output directory's
`experiment.json` manifest, which is managed by RunStore. Use the original
input configuration for resume and analysis. Individual completed Run recipes
are saved as attempt-level `config.json` files; replay them as the common
config of a new one-variant, one-seed group.

## Run, resume, and regenerate

```sh
# Train all nine runs, evaluate returned models, and generate reports/figures.
uv run --extra torch python -m trainlib experiment --parameters-file example/cli/experiment.json

# Retry failures or add new named runs; skip completed runs.
uv run --extra torch python -m trainlib experiment --parameters-file example/cli/experiment.json --resume

# Rebuild reports/figures from saved results and records; no model construction.
uv run --extra torch python -m trainlib experiment --parameters-file example/cli/experiment.json --analyze

# Use a separate output directory and hide progress/console tables.
uv run --extra torch python -m trainlib experiment --parameters-file example/cli/experiment.json --output runs/another-comparison --quiet
```

To extend the experiment, append seeds or add variants/groups and use `--resume`.
Existing named configurations and metadata must remain unchanged. Summary settings may
change when regenerating analysis. `groups` and `metrics` filter saved dataset
scores; `run_groups`, `variants`, and `seeds` select runs. Metrics use channel-qualified names
such as `regression.mse`; no separate scoring configuration is required.

`--continue-on-error` retains failed attempts and continues other runs;
successful results are summarized with partial coverage unless `summary`
explicitly overrides `allow_partial`. `--parameters-json` accepts the same
configuration inline instead of a file. Config file references are relative
to their containing file; runtime/output paths use the working directory. For the Python equivalent, call
`trainlib.cli.experiment.run(config)` or `run_from_json(parameters_file=...)`.

## Outputs

Each run writes checkpoints, TensorBoard events (including its model graph),
record data, final losses/metrics, history CSV, final text/CSV/TeX reports,
and learning curves. Progress bars and a final console table are enabled;
periodic console tables follow the example's Reporter settings.

Aggregate outputs under `analysis/` include summary CSV/JSON/TeX, publication
tables, the performance plot, and matched-seed difference summaries/tables.
Training produces these automatically. `--analyze` also regenerates per-run
reports and learning curves by default. Prediction scatter/residual plots and
the custom sinusoidal figure remain features of the Python repeated example;
this JSON example uses the default record-based analysis.

The CLI unit tests check expansion and stable identities when adding seeds,
then execute a reduced one-group, one-seed run through the JSON entry point,
including saved state, the expanded manifest, and aggregate analysis.
