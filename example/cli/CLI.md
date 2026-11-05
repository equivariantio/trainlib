# Single-run supervised example

From the `trainlib` package directory, with a `uv`-managed environment:

```sh
uv run python -m trainlib \
    --log-level 20 \
    train \
    --parameters-file example/cli/run.json
```

A fresh installation also exposes the equivalent trainlib console command.
`example.json` is a standalone `TrainRun` recipe: `train` constructs a Trainer
and calls its training method directly. It does not create an Experiment,
RunStore, or experiment manifest. To manage a single run through an Experiment,
use the `experiment` command with a one-entry `runs` mapping instead.

## What runs
- RandomXYDataset: 2,048 independent Gaussian examples with two input and two
  target coordinates each; tensors have shape `[batch, 2]`.
- Randomized split: 1,024 training, 512 validation, and 512 auxiliary examples.
- MLP: 2 -> 32 -> 32 -> 2, with ReLU hidden activations.
- SimpleOptimizer: PyTorch SGD, learning rate 0.01, momentum 0.9, weight decay
  0.0001, and gradient-norm clipping at 1.0.
- SupervisedLoss: PyTorch MSELoss with mean reduction over batch and output
  coordinates. The validation objective shares the same loss unless explicitly
  configured separately.
- CPU execution, seed 42, batches of 64, at most 30 epochs, validation-based early
  stopping after eight stagnant epochs, and best-objective-state restoration.

This preserves the existing random dataset: inputs and targets are independent.
It exercises supervised training but is not a learnable regression benchmark.
Held-out MSE should generally be near the unit target variance; substantial
improvement below that is not expected. The auxiliary split is monitored each
epoch and does not influence checkpoint selection. After best-state restoration,
`final_splits` separately evaluates train, validation, and test again under the
`final` record session.

## Output and configuration
Console summaries and a progress bar are enabled. TensorBoard events and periodic
full-objective checkpoints go under example/runs/mlp-sgd/, each in the configured
train session directory. Checkpoints are written every five epochs; early stopping can
occur between writes. Best-state restoration returns the selected model in the
Python API; the CLI does not additionally export a final model checkpoint.

Paths are relative to the current working directory, not the JSON file.

Set reporter.kwargs.progress, .console, or .tensorboard to false to disable
individual live outputs. Use device to select another device.

SupervisedDataLoader supplies inputs and labels, and SupervisedLoss explicitly
consumes the estimator output and labels. Loss/optimizer component strings resolve recursively inside their
respective constructor kwargs. --parameters-json is an alternative to the file
argument; exactly one source is required.

Passing --load-only builds the Trainer but does not train it. Through the
Python API, run_from_json(parameters_file=...) returns that Trainer in load-only
mode and the selected Estimator after training otherwise.
The returned load-only Trainer does not retain loaders or deferred training
options. To train it later, supply them explicitly, for example
`trainer.train(train_loader, val_loader, max_epochs=30)`. Use
`prepare_train_run` and `construct_train_run` directly if prepared loaders are also needed.

The input file is the same TrainRun TypedDict configuration saved as an Experiment
attempt's `config.json`. Registered component descriptions contain `name` and
`kwargs`; execution settings such as `device` and `max_epochs` are direct Run
fields. The runner constructs fresh components and Trainer, then supplies loaders
and settings to its normal train method.

To replay a saved built-in configuration in another output directory:

    python -m trainlib train --parameters-file PATH/config.json --output runs/replay

`--output` overrides the checkpoint/TensorBoard root and saves the recipe there.
`--load-only` and `--output` are execution switches, not configuration fields.
Custom component registry entries must be installed/registered before replay.
The repeated example supplies its own replay entry point for that registration.

The CLI unit tests load this recipe and execute a reduced one-epoch version in
a temporary directory, including the standalone parser/dispatch path.
