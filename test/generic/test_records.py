import json
from pathlib import Path
from collections.abc import Mapping, Iterable

import pytest

from trainlib.record import RecordIndex, RecordProcessor
from trainlib.channel import Channel, ReducableChannel, ReportableChannel
from trainlib.channels import LossChannel, RegressionChannel
from trainlib.utils.artifacts import read_records, write_records
from trainlib.channels.regression import RegressionObservation


class CountChannel(ReportableChannel[int, int, int]):
    name = "count"

    @classmethod
    def reduce(cls, values: Iterable[int]) -> int:
        return sum(values)

    @classmethod
    def report(cls, reduction: int) -> Mapping[str, float]:
        return {"items": float(reduction)}


class NoteChannel(Channel[str, str]):
    name = "note"


def test_loss_summary_weights_batches_by_their_denominators() -> None:
    records = RecordIndex()
    batches = [((6.0, 3.0), (8.0, 2.0)), ((10.0, 1.0), (1.0, 1.0))]
    for batch, value in enumerate(batches):
        records.add(
            LossChannel,
            value,
            session="train",
            group="val",
            epoch=1,
            batch=batch,
        )

    assert records.values(LossChannel) == tuple(batches)
    assert records.reduce(LossChannel) == (4.0, 3.0)
    assert LossChannel.report((4.0, 3.0)) == {"loss_0": 4.0, "loss_1": 3.0}
    assert RecordProcessor(records).metric_groups("train") == {
        "val": {"loss.loss_0": {1: 4.0}, "loss.loss_1": {1: 3.0}},
    }


def test_loss_reduction_rejects_inconsistent_term_counts() -> None:
    with pytest.raises(ValueError):
        LossChannel.reduce([((2.0, 1.0),), ((2.0, 1.0), (3.0, 1.0))])


def test_loss_records_keep_reports_after_json_round_trip(
    tmp_path: Path,
) -> None:
    records = RecordIndex()
    records.add(
        LossChannel,
        ((6.0, 3.0), (8.0, 2.0)),
        session="final",
        group="test",
        epoch=2,
        batch=0,
    )
    path = tmp_path / "records.json"

    write_records(path, records)
    restored = read_records(path, [LossChannel])

    # JSON turns tuples into lists; reductions must still preserve term order.
    assert restored.reduce(LossChannel) == (2.0, 4.0)
    assert restored[0].session == "final"
    assert restored[0].epoch == 2
    assert RecordProcessor(restored).metric_groups() == {
        "test": {"loss.loss_0": {2: 2.0}, "loss.loss_1": {2: 4.0}},
    }


def test_reducible_channel_is_summarized_but_not_reported() -> None:
    class WordsChannel(ReducableChannel[str, str, tuple[str, ...]]):
        name = "words"

        @classmethod
        def reduce(cls, values: Iterable[str]) -> tuple[str, ...]:
            return tuple(values)

    records = RecordIndex()
    records.add(WordsChannel, "hello", session="test", group="val", epoch=0)

    assert records.summaries("group", "epoch") == {
        ("val", 0): {"words": ("hello",)},
    }
    assert RecordProcessor(records).metric_groups() == {}


@pytest.mark.parametrize("second_epoch", [2, 3])
def test_scores_require_one_snapshot_across_metrics_and_groups(
    second_epoch: int,
) -> None:
    records = RecordIndex()
    for group, epoch in [("val", 2), ("test", second_epoch)]:
        records.add(
            LossChannel,
            ((6.0, 3.0), (8.0, 2.0)),
            session="final",
            group=group,
            epoch=epoch,
        )
    processor = RecordProcessor(records)

    if second_epoch == 2:
        assert processor.scores("final") == {
            "val": {"loss.loss_0": 2.0, "loss.loss_1": 4.0},
            "test": {"loss.loss_0": 2.0, "loss.loss_1": 4.0},
        }
    else:
        with pytest.raises(ValueError, match="one model snapshot"):
            processor.scores("final")


def test_selected_records_preserve_channels_and_use_report_adapter() -> None:
    records = RecordIndex()
    for session, count in [("old", 100), ("new", 2), ("new", 3)]:
        records.add(CountChannel, count, session=session, group="val", epoch=0)
    records.add(NoteChannel, "retained", session="new", group="val", epoch=0)

    selected = records.select(session="new")
    assert selected.values(CountChannel) == (2, 3)
    assert selected.values(NoteChannel) == ("retained",)
    assert RecordProcessor(selected).metric_groups() == {
        "val": {"count.items": {0: 5.0}},
    }
    assert len(records) == 4

    class ConflictingChannel(CountChannel):
        pass

    with pytest.raises(ValueError, match="Conflicting channel"):
        selected.register(ConflictingChannel)


def test_regression_codec_and_reduction_preserve_dataset_metrics() -> None:
    observations = [
        RegressionObservation(
            target=[[0.0], [2.0]],
            prediction=[[1.0], [2.0]],
        ),
        RegressionObservation(target=[[4.0]], prediction=[[2.0]]),
    ]
    restored = [
        RegressionChannel.decode(
            json.loads(json.dumps(RegressionChannel.encode(o)))
        )
        for o in observations
    ]

    assert restored == observations

    # Dataset-wide R² uses all three targets, not an average of batch scores.
    assert RegressionChannel.reduce(restored) == pytest.approx(
        {"mse": 5 / 3, "mae": 1.0, "r2": 3 / 8},
    )
