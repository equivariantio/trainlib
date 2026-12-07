from pathlib import Path

import torch
import pytest
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)

from trainlib.record import RecordIndex
from trainlib.channels import LossChannel
from trainlib.backends.torch.reporter import TorchReporter
from trainlib.backends.torch.estimators.mlp import MLP


@pytest.mark.filterwarnings(
    r"ignore:`torch\.jit\.trace(_method)?` is deprecated:"
    r"FutureWarning:torch\.jit\._trace"
)
def test_tensorboard_traces_model_and_writes_new_records(
    tmp_path: Path,
) -> None:
    records = RecordIndex()
    records.add(
        LossChannel, ((9.0, 1.0),), session="train", group="val", epoch=1
    )
    model = MLP(input_dim=1, output_dim=1, verbose=False)
    batch = {"inputs": torch.ones(2, 1), "labels": torch.zeros(2, 1)}

    with SummaryWriter(str(tmp_path)) as writer:
        reporter = TorchReporter(
            progress=False,
            console=False,
            tensorboard=False,
            trace_graph=True,
            summary_writer=writer,
        )
        with reporter.session("train", start_position=len(records)) as session:
            session.observe_batch(batch, model)
            records.add(
                LossChannel,
                ((6.0, 2.0),),
                session="train",
                group="val",
                epoch=2,
            )
            session.summarize(2, records)
            session.summarize(2, records)

    events = EventAccumulator(str(tmp_path)).Reload()
    assert events.Graph().node
    scalars = events.Scalars("val-loss.loss_0")
    assert [(event.step, event.value) for event in scalars] == [(2, 3.0)]
