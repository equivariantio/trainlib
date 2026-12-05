"""The generic run and reporting paths import without a native backend."""

import sys
import subprocess


def test_core_imports_without_torch_or_jax():
    script = """
import sys
from importlib.abc import MetaPathFinder

class RejectBackends(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "jax", "flax", "optax", "tensorboard"}:
            raise AssertionError(f"Unexpected backend import: {fullname}")

sys.meta_path.insert(0, RejectBackends())
from trainlib.cli import create_parser
from trainlib.dataloaders import dataloader_map
from trainlib.datasets import dataset_map
from trainlib.estimators import estimator_map
from trainlib.estimators.mlp import dense_layer_widths
from trainlib.execution import worker
from trainlib.measures import measure_map

create_parser()
assert dataloader_map["supervised_data_loader"].__module__ == "trainlib.dataloaders.memory"
assert dataset_map["random_xy_dataset"].__name__ == "NumpyRandomXYDataset"
assert measure_map["regression_measure"].__name__ == "RegressionMeasure"
assert "mlp" not in estimator_map
assert dense_layer_widths(3, (4, 5), 2) == ((3, 4), (4, 5), (5, 2))
"""
    subprocess.run([sys.executable, "-c", script], check=True)
