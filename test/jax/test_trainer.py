"""Exercise the shared training loop with an NNX estimator and Optax."""

# ruff: noqa: E402
import json

import numpy as np
import pytest

jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("flax")
optax = pytest.importorskip("optax")

from flax import nnx
from domainlib.datasets import RecordDataset

from trainlib.cli import create_parser
from trainlib.channels import LossChannel, RegressionChannel
from trainlib.reporter import Reporter
from trainlib.estimator import SupervisedEstimator, AdversarialEstimator
from trainlib.dataloader import MemoryDataLoader
from trainlib.backends.jax.measure import JaxRegressionMeasure
from trainlib.backends.jax.session import jax_rngs
from trainlib.backends.jax.trainer import JaxTrainer
from trainlib.backends.jax.estimator import (
    SupervisedJaxEstimator,
    AdversarialJaxEstimator,
    UnsupervisedJaxEstimator,
)
from trainlib.backends.jax.estimators import MLP, estimator_map
from trainlib.backends.jax.losses.simple import SupervisedJaxLoss
from trainlib.backends.jax.optimizers.simple import SimpleJaxOptimizer


def test_jax_estimator_hierarchy_registers_nested_nnx_models():
    class Pair(AdversarialJaxEstimator):
        def __call__(self, data):
            return self.estimator_a(data) + self.estimator_b(data)

    mlp = estimator_map["mlp"]
    assert mlp is MLP
    assert issubclass(mlp, SupervisedJaxEstimator)
    assert issubclass(mlp, UnsupervisedJaxEstimator)
    assert issubclass(mlp, SupervisedEstimator)
    assert issubclass(Pair, AdversarialEstimator)

    pair = Pair(mlp(1, 1, rngs=jax_rngs(1)), mlp(1, 1, rngs=jax_rngs(2)))
    assert set(nnx.state(pair, nnx.Param)) == {"estimator_a", "estimator_b"}
    assert len(pair({"inputs": jnp.ones((2, 1))})) == 2


@pytest.mark.parametrize("jit_batch", [False, True])
def test_jax_training_updates_parameters_and_records_loss(tmp_path, jit_batch):
    estimator = MLP(1, 1, rngs=jax_rngs(7))
    inputs = np.array([[-1.0], [1.0]], dtype=np.float32)
    initial = np.asarray(estimator({"inputs": jnp.asarray(inputs)})[0]).copy()
    labels = initial + 1
    dataset = RecordDataset(list(zip(inputs, labels, strict=True)))
    loader = MemoryDataLoader(
        dataset,
        lambda batch: {"inputs": batch[0], "labels": batch[1]},
        batch_size=2,
    )
    trainer = JaxTrainer(
        estimator,
        SimpleJaxOptimizer(optax.sgd(0.1)),
        SupervisedJaxLoss(optax.squared_error),
        measures={
            RegressionChannel: JaxRegressionMeasure(capture_inputs=True)
        },
        reporter=Reporter(progress=False, console=False),
        chkpt_dir=tmp_path,
        jit_batch=jit_batch,
    )

    trainer.train(
        loader,
        max_epochs=1,
        chkpt_every=2,
        session_name="jax",
        restore_best=False,
    )

    records = trainer.record_index.select(session="jax", group="train")
    assert records.reduce(LossChannel, epoch=0) == pytest.approx((1.0,))
    assert records.reduce(LossChannel, epoch=1) == pytest.approx((0.64,))
    assert records.reduce(RegressionChannel, epoch=1)["mse"] == pytest.approx(
        0.64
    )
    (observation,) = records.values(RegressionChannel, epoch=1)
    assert observation.inputs == inputs.tolist()
    np.testing.assert_allclose(
        np.asarray(estimator({"inputs": jnp.asarray(inputs)})[0]),
        initial + 0.2,
        atol=1e-6,
    )


@pytest.mark.parametrize("reduction, expected", [("mean", 7.5), ("sum", 30.0)])
def test_jax_loss_reports_element_mean_independently_of_reduction(
    reduction, expected
):
    estimator = MLP(1, 2, rngs=jax_rngs(7))
    batch = {
        "inputs": jnp.zeros((2, 1)),
        "labels": jnp.array([[1.0, 2.0], [3.0, 4.0]]),
    }
    loss = SupervisedJaxLoss(optax.squared_error, reduction=reduction)

    (value,) = loss.term(estimator, batch)

    assert float(value) == pytest.approx(expected)
    assert loss.reporting_statistics(value, 0, batch) == pytest.approx(
        (30.0, 4.0)
    )


def test_cli_constructs_jax_run_and_saves_native_state(tmp_path):
    config = {
        "groups": {
            "training": {
                "run": "jax_train",
                "common": {
                    "estimator": {
                        "name": "mlp",
                        "kwargs": {"input_dim": 1, "output_dim": 1},
                    },
                    "optimizer": {
                        "name": "simple_optimizer",
                        "kwargs": {
                            "transformation": {
                                "name": "sgd",
                                "kwargs": {"learning_rate": 0.1},
                            },
                        },
                    },
                    "loss": {
                        "name": "supervised_loss",
                        "kwargs": {"criterion": "squared_error"},
                    },
                    "measures": {
                        "regression_channel": {"name": "regression_measure"},
                    },
                    "data": {
                        "dataset": {
                            "name": "random_xy_dataset",
                            "kwargs": {
                                "num_samples": 4,
                                "input_dim": 1,
                                "output_dim": 1,
                            },
                        },
                        "dataloader": {"name": "supervised_data_loader"},
                    },
                    "max_epochs": 1,
                    "jit_batch": True,
                },
            },
        },
        "summary": {"plots": False, "resamples": 10},
    }
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "output"
    args = create_parser().parse_args(
        [
            "experiment",
            "--parameters-file",
            str(path),
            "--output",
            str(output),
            "--quiet",
        ]
    )
    args.func(args)

    (state,) = output.glob("runs/*/attempt-*/state.pkl")
    assert list((state.parent / "checkpoints").rglob("*.pkl"))
    assert not (state.parent / "tensorboard").exists()
    assert (output / "analysis" / "summary.json").is_file()
