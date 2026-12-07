"""The shared training flow dispatches each objective stage in order."""

from trainlib.loss import Loss
from trainlib.trainer import Trainer


class TwoStageLoss(Loss):
    def flow(self, apply):
        _, target = apply(self.first)
        apply(self.second, target=target)

    def first(self, data, estimator):
        return (float(estimator["value"]), data["target"])

    def second(self, data, estimator, *, target):
        return (float(target - estimator["value"]),)

    def reporting_statistics(self, data, value, term):
        return value, 1.0


class FlowProbe(Trainer):
    @staticmethod
    def _train_batch(
        data, estimator, components, stage, index, /, *args, **kwargs
    ):
        result = stage(data, estimator, *args, **kwargs)
        estimator["value"] += components[index]
        return result

    @staticmethod
    def _eval_batch(
        data, estimator, components, stage, index, /, *args, **kwargs
    ):
        return stage(data, estimator, *args, **kwargs)


def test_loss_flow_forwards_auxiliary_outputs_and_applies_updates_in_order():
    estimator = {"value": 1}
    loss = TwoStageLoss()
    batch = {"target": 10}
    components = (2, 4)

    assert FlowProbe._execute_flow(
        batch, estimator, loss, components, train=False
    ) == (1.0, 9.0)
    assert estimator["value"] == 1

    assert FlowProbe._execute_flow(
        batch, estimator, loss, components, train=True
    ) == (1.0, 7.0)
    assert estimator["value"] == 7
