# Repeated regression with Torch and JAX

From the trainlib package directory, with the relevant backend installed:

```sh
uv run --extra torch python example/experiment/torch_regression.py
uv run --extra jax python example/experiment/jax_regression.py --jit-batch
```

Both entry points train the package's MLP in three sizes over seeds 1, 2, and 3.
They use Adam to minimize MSE and report MSE, MAE, and R². The target is
sin(x₀) + 0.4 x₁ plus Gaussian noise. The models share the same NumPy-generated
data within each seed, including across backends. The validation split selects
a checkpoint, and the test split is evaluated after restoring it.

The shared example registers the dataset and a response-recovery figure.
`RunGroup` specifies the shared settings and model sizes. `Experiment` expands
the seeds and writes histories, regression diagnostics, and paired comparisons
against the smallest model. The two runs use the same regression channel
with their backend's native measure. The example's custom figure reads the
saved test inputs, targets, and predictions.

The Torch example writes TensorBoard graphs and scalars by default.
Pass `--no-tensorboard` to disable them. The JAX example uses JAX, Flax NNX,
and Optax, and supports either eager execution or `--jit-batch`. Both examples
write the usual Trainlib run artifacts for trainweb.

```sh
# Add a seed to the Torch experiment.
uv run --extra torch python example/experiment/torch_regression.py --seeds 1 2 3 4 --resume

# Regenerate JAX reports from a completed JIT run.
uv run --extra jax python example/experiment/jax_regression.py --jit-batch --analyze
```

The default output directories are `runs/regression-torch` and
`runs/regression-jax`. Use the same `--epochs` (default 40), seeds, and backend
options when analyzing or resuming an existing configuration. `--output` and
`--quiet` are available for both entry points.
