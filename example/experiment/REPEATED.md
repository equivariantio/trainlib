# Repeated regression using package defaults

This example uses a RunGroup of named variants and shared `common` configuration. Its custom dataset, estimator, and response plot serve the sinusoidal
task rather than an older Experiment interface. For a built-in-only JSON
experiment with three MLP sizes and no custom code, see
[RUN_GROUPS.md](../../RUN_GROUPS.md) and [experiment.json](../cli/experiment.json).

From the trainlib package directory, with dependencies installed:

    uv run python example/experiment/repeated_regression.py

The example trains three MLP sizes over seeds 1, 2, 3. Each model minimizes MSE
with Adam and reports MSE, MAE and R². The target is sin(x₀) + 0.4 x₁ plus
Gaussian noise; x₂ is irrelevant. Models share the same data within each seed.
Validation selects checkpoints; the held-out test set is evaluated afterward.

The example defines its registered model and dataset and one custom
`response_recovery(records)` figure. The selected `RegressionPlotter` adds
prediction diagnostics without a builder or custom reporting subclass:

- `RegressionMeasure` returns a dataclass containing detached targets/predictions
  and optional inputs. The channel encodes/decodes that observation for JSON
  persistence. Its `RegressionChannel` class computes dataset-level
  MSE, MAE and R² and supplies numeric report columns.
- The Run explicitly pairs `measure` with `measure_channel="regression_channel"`;
  the Measure itself stores no channel or reporting policy.
- `RunGroup(TrainRun, variants, common=common)` takes named partial
  configurations; `Experiment` supplies the seed schedule. Common fields supply optimizer/loss/data settings.
  Construction seeds the backends and creates data before model parameters,
  so dataset seed forwarding is unnecessary. Trainer handles fresh final
  evaluation after model selection.
- All reportable final scores are saved. Analysis selects the `test` group and
  `regression.mse`, `regression.mae`, and `regression.r2` for comparisons.
- `Tabulator` and `Reporter` use the registered channel reducers for histories,
  console tables and TensorBoard. No table rendering overrides are needed.
- `RegressionPlotter` interprets saved regression observations for the three
  prediction diagnostic figures.
- Experiment `figures` registers the custom figure without subclassing.
- `comparisons` requests seed-paired variant-minus-reference tables.

The custom figure queries `records.values(RegressionChannel, session="final",
group="test")`; no record-type filtering or scalar/observation union is needed.

## Commands

    # Add seeds to the same experiment; existing completed runs are skipped.
    uv run python example/experiment/repeated_regression.py --seeds 1 2 3 4 --resume

    # Regenerate all tables and figures without training or inference.
    uv run python example/experiment/repeated_regression.py --seeds 1 2 3 4 --analyze

    # Suppress console/progress output, or disable TensorBoard.
    uv run python example/experiment/repeated_regression.py --output runs/quiet --quiet
    uv run python example/experiment/repeated_regression.py --output runs/no-tb --no-tensorboard

`--epochs` defaults to 40; preserve this setting when resuming/analyzing.
The default output is `runs/regression-example`, with example_version=8.
Use a fresh directory for the simplified experiment/result format (schema 3).

The example's custom model and dataset are registered when its module is loaded.
To replay an individual saved configuration without creating an Experiment:

    uv run python example/experiment/repeated_regression.py --replay PATH/config.json --output runs/replay

This registers those implementations and delegates to the ordinary CLI run
function. It does not require the original Experiment. Configurations using only built-in registry entries can instead
be passed directly to `python -m trainlib train --parameters-file ...`.

## Outputs

Each attempt contains `history.csv`, `final.csv/.txt/.tex`, `learning-curves.pdf`,
`actual-predicted.pdf`, `residuals.pdf`, `residual-distribution.pdf`, and the custom
`response-recovery.pdf`, together with records, scores, checkpoints and metadata.
Final reports describe the returned model; histories describe training epochs.
The custom plot subtracts 0.4 x₁ to expose the sinusoidal response.

The outer progress bar names the model/seed; the inner bar adds epoch/phase.
Console tables are disabled by the example reporter configuration.
TensorBoard receives configuration text, a traced computation graph and scalar
loss/measure histories. To inspect all runs:

    tensorboard --logdir runs/regression-example

`analysis/` contains means, sample deviations, bootstrap confidence intervals,
publication tables and `performance.pdf`. R² is ranked higher-is-better.
`analysis/paired-differences/` compares medium/large models against the small one
using matching seeds. Negative differences favor larger models for MSE/MAE;
positive differences favor them for R².

All per-run figures now regenerate from saved records, including the standard
prediction plots. Sample-level snapshots are convenient for this small example;
large workflows should use custom sufficient-statistic channel values and bounded
previews. R² is computed over all samples in a group, never averaged over batches.
Incomplete runs restart in fresh attempt folders; exact mid-epoch replay is not
implied. Training/figure pipelines were not executed locally for this update.
