"""In-memory batching using the shared NumPy collation path."""

import numpy as np
import pytest
from domainlib.datasets import RecordDataset

from trainlib.dataloader import MemoryDataLoader
from trainlib.dataloaders import dataloader_map


@pytest.mark.parametrize("drop_last", [False, True])
def test_memory_loader_collates_records_and_respects_tail_policy(drop_last):
    dataset = RecordDataset(
        [{"inputs": [index, index + 1], "label": index} for index in range(5)]
    )
    loader = MemoryDataLoader(
        dataset,
        lambda batch: {
            "inputs": np.stack(batch["inputs"], axis=1),
            "labels": batch["label"],
        },
        batch_size=2,
        drop_last=drop_last,
    )

    batches = list(loader)
    expected = list(range(4 if drop_last else 5))
    assert len(batches) == len(loader) == (2 if drop_last else 3)
    np.testing.assert_array_equal(
        np.concatenate([batch["labels"] for batch in batches]), expected
    )
    np.testing.assert_array_equal(
        np.concatenate([batch["inputs"] for batch in batches]),
        [[index, index + 1] for index in expected],
    )


@pytest.mark.parametrize("supervised", [False, True])
def test_objective_loaders_match_leading_batch_fields(supervised):
    dataset = RecordDataset(
        [(np.asarray([x, x + 1]), x * 2, str(x)) for x in range(2)]
    )
    name = (
        "supervised_data_loader" if supervised else "unsupervised_data_loader"
    )
    (batch,) = dataloader_map[name](dataset, batch_size=2)
    np.testing.assert_array_equal(batch["inputs"], [[0, 1], [1, 2]])
    if supervised:
        np.testing.assert_array_equal(batch["labels"], [0, 2])
    else:
        assert set(batch) == {"inputs"}
