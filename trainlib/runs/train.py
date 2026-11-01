"""Configuration for standard Trainer execution."""

from trainlib.run import Run, Component, DataConfig


class TrainRun(Run, total=False):
    """Run config for constructing a standard in-package Trainer setup."""

    estimator: Component
    optimizer: Component
    loss: Component
    val_loss: Component | None
    measure: Component | None
    measure_channel: str | None
    reporter: Component
    data: DataConfig
    auxiliary_splits: list[str]
    final_splits: list[str]
    device: str
    chkpt_dir: str
    tblog_dir: str
    trace_graph: bool
    max_epochs: int
    stop_after_epochs: int
    summarize_every: int
    chkpt_every: int
    session_name: str
    restore_best: bool
