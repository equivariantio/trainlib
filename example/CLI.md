# Single-run supervised example

From the trainlib package directory, with dependencies installed:

    python -m trainlib --log-level 20 train --parameters-file example/example.json

For a uv-managed environment:

    uv run python -m trainlib --log-level 20 train --parameters-file example/example.json

A fresh installation also exposes the equivalent trainlib console command.
The older symconf entry point is retained.

## What runs

- RandomXYDataset: 2,048 independent Gaussian examples with two input and two
  target coordinates each; tensors have shape [batch, 2].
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
epoch and does not influence checkpoint selection. It is not a separate final
test evaluation of the restored best model.

## Output and configuration

Console summaries and a progress bar are enabled. TensorBoard events and periodic
full-objective checkpoints go under example/runs/mlp-sgd/, each in a generated
session directory. Checkpoints are written every five epochs; early stopping can
occur between writes. Best-state restoration returns the selected model in the
Python API; the CLI does not additionally export a final model checkpoint.

Paths are relative to the current working directory, not the JSON file.

Set reporter_kwargs.progress, .console, or .tensorboard to false to disable
individual live outputs. Use trainer_kwargs.device to select another device.

The loss_inputs option is obsolete: SupervisedDataLoader already supplies inputs
and labels, and SupervisedLoss explicitly consumes the estimator output and
labels. Loss/optimizer component strings resolve recursively inside their
respective constructor kwargs. --parameters-json is an alternative to the file
argument; exactly one source is required.

Setting load_only to true builds the Trainer but does not train it. Through the
Python API, run_from_json(parameters_file=...) returns that Trainer in load-only
mode and the selected Estimator after training otherwise.

The example has been checked statically; no training run was executed locally.
