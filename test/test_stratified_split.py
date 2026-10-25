import random

import pytest
import torch

from trainlib.dataset import BatchedDataset
from trainlib.domain import SequenceDomain
from trainlib.utils.allocation import allocate_counts


class Records(BatchedDataset[int, dict, dict]):
    def _get_dataset_len(self):
        return len(self.domain)

    def _get_batch_for_item(self, index):
        return index, 0

    def _process_batch_data(self, data, index):
        return [data]

    def _process_item_data(self, data, index):
        return data


def test_tensor_strata_partition_indices_and_seed():
    dataset = Records(SequenceDomain([
        {"regime": torch.tensor(regime), "id": index}
        for index, regime in enumerate([0] * 12 + [1] * 12 + [2] * 24 + [3] * 48)
    ]))
    random.seed(7)
    splits = dataset.split([.625, .1875, .1875], stratify_by="regime", require_each=True)
    indices = [i for split in splits for i in split.indices]
    assert sorted(indices) == list(range(96))
    for split in splits:
        assert {int(item["regime"]) for item in split.items()} == {0, 1, 2, 3}
        assert [item["id"] for item in split.items()] == split.indices
    random.seed(7)
    repeated = dataset.split([.625, .1875, .1875], stratify_by="regime", require_each=True)
    assert [s.indices for s in splits] == [s.indices for s in repeated]


def test_small_allocation_rejected_without_reweighting():
    with pytest.raises(ValueError, match="empty"):
        allocate_counts(2, [.625, .1875, .1875], require_each=True)
    assert allocate_counts(96, [.125, .125, .25, .5]) == [12, 12, 24, 48]
