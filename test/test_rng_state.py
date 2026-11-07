"""Preparation consumes randomness without restarting the surrounding trial."""

import random

import numpy as np
import torch
import pytest

from trainlib.utils.session import seed_all_backends, preserve_rng_state


def draws():
    return random.random(), np.random.random(), torch.rand(1).item()


@pytest.mark.parametrize("fail", [False, True])
def test_preparation_restores_rng_streams_on_exit(fail):
    seed_all_backends(7)
    expected = draws()
    seed_all_backends(7)
    try:
        with preserve_rng_state():
            for _ in range(5):
                draws()
            if fail:
                raise RuntimeError("preparation failure")
    except RuntimeError:
        assert fail
    assert draws() == expected
