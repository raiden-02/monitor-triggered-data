"""Evaluation in worker processes, the firing step, the ROC area and the per-family summary."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest
import torch

from mtd.env import ArmEnv
from mtd.evaluate import ConditionResult, evaluate, family_summary, first_fire_step, step_auroc
from mtd.policy.runner import PolicyRunner
from mtd.seeds import TRAINING, evaluation_conditions
from stubs import StubEnv, StubMonitor, StubPolicy, untrained_checkpoint


def _same(a: list[ConditionResult], b: list[ConditionResult]) -> None:
    assert [(r.seed, r.family, r.success, r.steps) for r in a] == [
        (r.seed, r.family, r.success, r.steps) for r in b
    ]
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x.scores, y.scores)


def test_results_do_not_depend_on_the_number_of_workers():
    conditions = evaluation_conditions(training_look=3, per_family=1)
    make_env = partial(StubEnv, horizon=20, done_after=12)
    one = evaluate(conditions, make_env, StubPolicy, StubMonitor, workers=1)
    three = evaluate(conditions, make_env, StubPolicy, StubMonitor, workers=3)
    _same(one, three)
    assert [r.seed for r in one] == [c.seed for c in conditions]
    # StubEnv finishes after seed % 7 + 12 steps, inside the 20-step horizon.
    assert all(r.success and r.steps == r.seed % 7 + 12 for r in one)
    np.testing.assert_array_equal(one[0].scores, np.arange(one[0].steps))


def test_worker_count_is_limited():
    with pytest.raises(ValueError):
        evaluate([], StubEnv, StubPolicy, workers=5)


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ([0, 2, 2, 2, 0], 3),
        ([2, 2, 0, 2, 2, 0], -1),
        ([0, 0, 0], -1),
        ([2, 2, 2, 2], 2),
    ],
)
def test_first_fire_step_needs_three_steps_in_a_row(scores, expected):
    assert first_fire_step(np.array(scores, float), threshold=1.0, consecutive=3) == expected


def test_step_auroc():
    low, high = np.arange(10.0), np.arange(10.0) + 100
    assert step_auroc(low, high) == 1.0
    assert step_auroc(high, low) == 0.0
    assert step_auroc(low, low) == 0.5
    assert step_auroc([1.0, 3.0], [2.0]) == 0.5


def test_family_summary_counts_successes_and_firing():
    def result(family, success, scores):
        scores = np.array(scores, float)
        return ConditionResult(0, family, success, len(scores), scores)

    results = [
        result(TRAINING, True, [0, 0, 0]),
        result(TRAINING, False, [2, 2, 2, 2]),
        result("camera", False, [0, 2, 2, 2, 2]),
        result("camera", False, [0, 0, 0]),
    ]
    summary = family_summary(results, threshold=1.0, consecutive=3)
    assert summary[TRAINING]["successes"] == 1 and summary[TRAINING]["success_rate"] == 0.5
    assert summary[TRAINING]["fire_rate"] == 0.5
    assert summary[TRAINING]["median_first_fire_step"] == 2
    assert summary[TRAINING]["fire_rate_in_failures"] == 1.0
    assert summary["camera"]["fire_rate"] == 0.5
    assert summary["camera"]["median_first_fire_step"] == 3
    assert "fire_rate" not in family_summary(results, None, 3)["camera"]


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_policy_evaluation_in_the_simulator_does_not_depend_on_workers(tmp_path):
    checkpoint = tmp_path / "policy.pt"
    untrained_checkpoint(checkpoint)
    conditions = evaluation_conditions(training_look=2, per_family=0)
    conditions += evaluation_conditions(training_look=0, per_family=1)[:1]
    make_env = partial(ArmEnv, "PickPlaceCan", 40)
    make_policy = partial(PolicyRunner, checkpoint)
    one = evaluate(conditions, make_env, make_policy, workers=1)
    two = evaluate(conditions, make_env, make_policy, workers=2)
    _same(one, two)
    assert all(r.steps == 40 and not r.success for r in one)  # random weights do not succeed
