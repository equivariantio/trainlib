# JSON experiment example

From the trainlib package directory, with dependencies installed:

```sh
uv run python -m trainlib experiment --parameters-file example/cli/experiment.json
```

This runs three built-in MLP sizes over three seeds, using Adam and MSE, and
records MSE, MAE and R² through the built-in RegressionMeasure. There are no
custom classes, registry additions, build functions, or plotting callbacks.
The models use hidden widths `[8]`, `[32, 32]`, and `[64, 64, 32]`.

The data is the existing RandomXYDataset: 1,024 examples with independent random
two-dimensional inputs and targets. This demonstrates the experiment workflow,
not a learnable regression benchmark. Data and split membership match across
models within each seed. The 512/256/256 train/validation/test split uses
validation for checkpoint selection and test only for final evaluation.
The Python repeated regression example remains the learnable sinusoidal demo.

## Configuration

[`experiment.json`](../cli/experiment.json) is a small wrapper around the same
TrainRun descriptions used by
the single-run command:

- `groups`: one partial TrainRun per model group. The example specifies the
  architecture once for each of three MLP sizes.
- `seeds`: a shared list of seeds. The CLI expands `groups` × `seeds` before
  constructing the Experiment, generating names such as `mlp-small-1` and
  assigning each run's `group` and `seed` from that product.
- `runs`: an alternative explicit mapping of unique names to TrainRuns, useful
  for irregular comparisons. Supply either `runs` or `groups` with `seeds`.
  `seeds` cannot accompany explicit `runs`.
- `common`: shared Run fields. Each run overrides these at the top level;
  nested mappings merge by key; lists replace in full. Use a sole-key
  `{"$replace": value}` mapping to replace an inherited mapping explicitly.
- `output`: experiment directory, optionally overridden by `--output`.
- `metadata`: persisted experiment metadata, checked on resume.
- `comparisons`: compares medium/large against small on matched seeds.
- `summary`: optional arguments to `Experiment.analyze`, such as `confidence`,
  `resamples`, `plots`, `regenerate_runs`, and `publication`. The example enables
  publication tables, filters to test-set regression metrics, and ranks R²
  as higher-is-better. All channel metrics remain saved for later filtering.

For example, these two group templates produce six runs:

```json
{
  "groups": {
    "small": {"estimator": {"name": "mlp", "kwargs": {
      "input_dim": 2, "output_dim": 2, "hidden_dims": [8]
    }}},
    "medium": {"estimator": {"name": "mlp", "kwargs": {
      "input_dim": 2, "output_dim": 2, "hidden_dims": [32, 32]
    }}}
  },
  "seeds": [1, 2, 3]
}
```

Supply the shared data, optimizer, loss, and other settings in `common`, as in
the full example. Group keys and the seed list determine generated identities;
any `group` or `seed` inside a template is replaced. `common` merges with each
expanded run exactly as it does with explicit runs. The expansion is confined
to CLI input handling; Experiment and RunStore receive ordinary named runs.

`common.measure_channel` selects how Trainer records the configured
Measure's output. This example sets it to `"regression_channel"`; both the
Measure and its recording channel are required when enabling measurements.
`trainlib.channels.channel_map` supplies classes such as `regression_channel`
(`RegressionChannel`) used to select and decode saved observations. The stored
record name remains `regression`. Custom workflows can register their own
class there before invoking the command, or pass channel classes directly
to the Python Experiment interface. No channel constructors are called.

The experiment input file is distinct from the output directory's
`experiment.json` manifest, which is managed by RunStore. Use the original
input configuration for resume and analysis. Individual completed Run recipes
are still saved as attempt-level `config.json` files usable by `train`.

## Run, resume, and regenerate

```sh
# Train all nine runs, evaluate returned models, and generate reports/figures.
uv run python -m trainlib experiment --parameters-file example/cli/experiment.json

# Retry failures or add new named runs; skip completed runs.
uv run python -m trainlib experiment --parameters-file example/cli/experiment.json --resume

# Rebuild reports/figures from saved results and records; no model construction.
uv run python -m trainlib experiment --parameters-file example/cli/experiment.json --analyze

# Use a separate output directory and hide progress/console tables.
uv run python -m trainlib experiment --parameters-file example/cli/experiment.json --output runs/another-comparison --quiet
```

To extend the compact experiment, append seeds or add groups and use `--resume`.
For explicit configs, add entries to `runs`. Existing
named configurations and metadata must remain unchanged. Summary settings may
change when regenerating analysis. `groups` and `metrics` filter saved dataset
scores; `run_groups` and `seeds` select runs. Metrics use channel-qualified names
such as `regression.mse`; no separate scoring configuration is required.

`--continue-on-error` retains failed attempts and continues other runs;
successful results are summarized with partial coverage unless `summary`
explicitly overrides `allow_partial`. `--parameters-json` accepts the same
configuration inline instead of a file. Paths are relative to the working
directory. For the Python equivalent, call
`trainlib.cli.experiment.run(config)` or `run_from_json(parameters_file=...)`.

## Outputs

Each run writes checkpoints, TensorBoard events (including its model graph),
record data, final losses/metrics, history CSV, final text/CSV/TeX reports,
and learning curves. Progress bars and a final console table are enabled;
periodic console tables are disabled in the example's Reporter settings.

Aggregate outputs under `analysis/` include summary CSV/JSON/TeX, publication
tables, the performance plot, and matched-seed difference summaries/tables.
Training produces these automatically. `--analyze` also regenerates per-run
reports and learning curves by default. Prediction scatter/residual plots and
the custom sinusoidal figure remain features of the Python repeated example;
this JSON example uses the default record-based analysis.

The CLI unit tests check expansion and stable identities when adding seeds,
then execute a reduced one-group, one-seed run through the JSON entry point,
including saved state, the expanded manifest, and aggregate analysis.
