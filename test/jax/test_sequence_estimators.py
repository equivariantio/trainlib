"""Check JAX recurrent output contracts and transformer mask semantics."""

# ruff: noqa: E402
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
nnx = pytest.importorskip("flax.nnx")

from trainlib.construction import construct_component
from trainlib.backends.jax.estimators import estimator_map, SequenceTransformer


@pytest.mark.parametrize(
    "name, options, shapes",
    [
        (
            "lstm",
            {"hidden_dim": 4, "bidirectional": True, "num_layers": 2},
            ((3, 2), (4, 3, 4), (4, 3, 4)),
        ),
        (
            "multihead_lstm",
            {"hidden_dim": 4, "head_dims": [1, 2]},
            ((3, 2), (3, 3)),
        ),
        ("multihead_lstm", {"hidden_dim": 4}, ((3, 2), (3, 0))),
        (
            "conv_gru",
            {"gru_dim": 4, "conv_dim": 3, "temporal_dim": 4},
            ((3, 2, 2),),
        ),
    ],
    ids=[
        "bidirectional",
        "auxiliary-heads",
        "no-auxiliary-heads",
        "convolutional",
    ],
)
def test_recurrent_estimators_support_compiled_gradients(
    name, options, shapes
):
    model = construct_component(
        {
            "name": name,
            "kwargs": {
                "input_dim": 2,
                "output_dim": 2,
                "num_layers": 1,
                "verbose": False,
                **options,
            },
        },
        estimator_map,
        "estimator",
        rngs=nnx.Rngs(0),
    )
    inputs = jnp.linspace(-0.75, 0.75, 30).reshape(3, 2, 5)
    data = {"inputs": inputs}
    assert tuple(part.shape for part in model(data)) == shapes

    def objective(estimator, batch):
        return jnp.square(estimator(batch)[0]).mean()

    gradients = jax.tree.leaves(nnx.jit(nnx.grad(objective))(model, data))
    assert gradients and all(jnp.isfinite(grad).all() for grad in gradients)
    assert any(jnp.any(grad != 0) for grad in gradients)


def transformer(**kwargs):
    model = SequenceTransformer(
        input_dim=3,
        output_dim=2,
        d_model=8,
        nhead=2,
        num_layers=1,
        dropout=0,
        rngs=nnx.Rngs(0),
        **kwargs,
    )
    model.eval()
    return model


@pytest.mark.parametrize("pooling", ["first", "last", "mean", "none"])
def test_transformer_padding_matches_unpadded_sequence(pooling):
    assert estimator_map["sequence_transformer"] is SequenceTransformer
    model = transformer(pooling=pooling)
    inputs = jax.random.normal(jax.random.key(5), (1, 4, 3))
    padded = jnp.concatenate((inputs, jnp.full((1, 2, 3), jnp.nan)), axis=1)

    predict = nnx.jit(lambda model, data: model(data))
    (expected,) = predict(model, {"inputs": inputs})
    (actual,) = predict(
        model,
        {
            "inputs": padded,
            "padding_mask": jnp.array([[False] * 4 + [True] * 2]),
        },
    )
    if pooling == "none":
        np.testing.assert_array_equal(actual[:, 4:], 0)
        actual = actual[:, :4]
    # The two sequence lengths can use different GPU kernels. Allow for
    # the observed float32 differences while requiring valid outputs.
    np.testing.assert_allclose(actual, expected, atol=2e-4, equal_nan=False)


def test_causal_transformer_tokens_ignore_future_inputs():
    model = transformer(pooling="none", causal=True, norm_first=False)
    inputs = jax.random.normal(jax.random.key(5), (1, 8, 3))
    changed = inputs.at[:, 4:].add(10)
    (before,) = model({"inputs": inputs})
    (after,) = model({"inputs": changed})
    np.testing.assert_allclose(before[:, :4], after[:, :4], atol=1e-6)


def test_transformer_invalid_padding_fails_eager_and_signals_under_jit():
    model = transformer()
    data = {
        "inputs": jnp.ones((2, 3, 3)),
        "padding_mask": jnp.array([[True, True, True], [False, True, False]]),
    }
    with pytest.raises(ValueError, match="right-padding"):
        model(data)
    (predictions,) = nnx.jit(lambda model, data: model(data))(model, data)
    assert jnp.isnan(predictions).all()
