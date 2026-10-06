"""Small Experiment integration example; run explicitly after installing trainlib.

python examples/repeated_regression.py --output runs/regression --seeds 1 2 3
python examples/repeated_regression.py --output runs/regression --seeds 1 2 3 4 --resume
python examples/repeated_regression.py --output runs/regression --seeds 1 2 3 4 --analyze
"""

from typing import Unpack
from argparse import ArgumentParser

import torch
from torch import nn, Tensor

from trainlib.domain import SequenceDomain
from trainlib.dataset import TupleDataset
from trainlib.trainer import Trainer
from trainlib.reporter import Reporter
from trainlib.estimator import Estimator
from trainlib.objective import SupervisedObjectiveKwargs
from trainlib.tabulator import Tabulator
from trainlib.experiment import (
    Score,
    RunSpec,
    Experiment,
    TrainingRun,
    TrainOptions,
)
from trainlib.losses.simple import SupervisedLoss
from trainlib.optimizers.simple import SimpleOptimizer
from trainlib.dataloaders.memory import SupervisedDataLoader

type Kw = SupervisedObjectiveKwargs[Tensor, Tensor]


class Regressor(Estimator[Kw]):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = (
            nn.Linear(3, 1)
            if width == 0
            else nn.Sequential(
                nn.Linear(3, width), nn.Tanh(), nn.Linear(width, 1)
            )
        )

    def forward(self, **kwargs: Unpack[Kw]) -> tuple[Tensor, ...]:
        return (self.net(kwargs["inputs"]),)


def data(seed):
    # A dedicated generator keeps data identical across methods for each seed.
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(448, 3, generator=generator)
    y = (
        x[:, :1].sin()
        + 0.4 * x[:, 1:2]
        + 0.1 * torch.randn(448, 1, generator=generator)
    )
    return x, y


class RegressionExperiment(Experiment[Kw, object]):
    def build(self, context):
        config = context.spec.config
        x, y = data(context.spec.seed)

        def loader(start, end, shuffle=False):
            domain = SequenceDomain(list(zip(x[start:end], y[start:end])))
            return SupervisedDataLoader(
                TupleDataset(domain), batch_size=32, shuffle=shuffle
            )

        model = Regressor(config["width"])
        trainer = Trainer(
            model,
            SimpleOptimizer(torch.optim.Adam, {"lr": 0.01}),
            SupervisedLoss(nn.MSELoss, {"reduction": "mean"}),
            device="cpu",
        )
        return TrainingRun(
            trainer,
            loader(0, 256, True),
            loader(256, 320),
            options=TrainOptions(
                max_epochs=config["epochs"], stop_after_epochs=8
            ),
            reporter=Reporter(trainer, console=False, tensorboard=False),
        )

    @torch.no_grad()
    def evaluate(self, context, run):
        x, y = data(context.spec.seed)
        run.trainer.estimator.eval()
        error = (
            run.trainer.estimator(inputs=x[320:], labels=y[320:])[0] - y[320:]
        )
        return [
            Score("test", "mse", error.square().mean().item()),
            Score("test", "mae", error.abs().mean().item()),
        ]

    def artifacts(self, context, run):
        for group, table in (
            Tabulator(run.trainer.record_index).tables().items()
        ):
            table.to_csv(context.directory / f"history-{group}.csv")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--output", default="runs/regression")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    runs = [
        RunSpec(name, seed, {"width": width, "epochs": 40})
        for name, width in (("linear", 0), ("mlp", 32))
        for seed in args.seeds
    ]
    experiment = RegressionExperiment(
        args.output, runs, metadata={"example_version": 1}
    )
    if not args.analyze:
        experiment.run(resume=args.resume, analyze=False)
    experiment.analyze(publication={})
