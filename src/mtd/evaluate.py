"""Running a policy on a fixed list of starting conditions, in a few simulator processes.

Each worker process builds one environment, one copy of the policy (on the GPU; the network is
small, so a copy per worker costs little and keeps the design to one process type) and,
optionally, one monitor, and reuses them for every condition it is handed. A condition's result
depends only on the condition: the environment resets from its seed and look, and the policy
reseeds its sampling noise from the same seed, one attempt at a time. So results do not depend
on the number of workers or on which worker runs which condition.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np
from scipy.stats import rankdata

from mtd.monitor import FiringRule
from mtd.rollout import Env, Policy, run_attempt
from mtd.seeds import Condition
from mtd.stats import wilson_interval

# Evaluation attempts are never recorded. This method name is not in `mtd.dataset.METHODS`, so
# `DatasetWriter` refuses such an attempt if one is ever passed to it by mistake.
_EVALUATION = "evaluation"

# One simulator process holds a few GB of memory, which limits how many can run at once.
MAX_WORKERS = 4


@dataclass(frozen=True)
class ConditionResult:
    """How the policy did on one condition."""

    seed: int
    family: str
    success: bool
    steps: int
    scores: np.ndarray  # (steps,) monitor score per step, NaN where no monitor ran


_worker: dict = {}


def _start_worker(
    make_env: Callable[[], Env],
    make_policy: Callable[[], Policy],
    make_monitor: Callable[[], object] | None,
) -> None:
    _worker["env"] = make_env()
    _worker["policy"] = make_policy()
    _worker["monitor"] = make_monitor() if make_monitor is not None else None


def _run_condition(condition: Condition) -> ConditionResult:
    attempt = run_attempt(
        _worker["env"],
        condition.seed,
        condition.look,
        method=_EVALUATION,
        expert_noise_std=0.0,  # the expert never drives without a takeover rule
        policy=_worker["policy"],
        monitor=_worker["monitor"],
    )
    return ConditionResult(
        seed=condition.seed,
        family=condition.family,
        success=attempt.info.success,
        steps=len(attempt.actor),
        scores=attempt.monitor_score,
    )


def evaluate(
    conditions: Sequence[Condition],
    make_env: Callable[[], Env],
    make_policy: Callable[[], Policy],
    make_monitor: Callable[[], object] | None = None,
    workers: int = MAX_WORKERS,
) -> list[ConditionResult]:
    """Run the policy once on every condition and return the results in the same order.

    The factories are called once in every worker process, so they must be picklable, e.g.
    `functools.partial(ArmEnv, "PickPlaceCan")` and `functools.partial(PolicyRunner, path)`.
    With `make_monitor`, every step is scored, but the monitor never hands control over.
    """
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}")
    workers = min(workers, len(conditions)) or 1
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=_start_worker,
        initargs=(make_env, make_policy, make_monitor),
    ) as pool:
        return list(pool.map(_run_condition, conditions))


def first_fire_step(
    scores: np.ndarray, threshold: float, consecutive: int, opening_steps: int = 0
) -> int:
    """The step at which a `FiringRule` watching these scores first fires, or -1 if never."""
    rule = FiringRule(threshold, consecutive, opening_steps)
    for step, score in enumerate(scores):
        if rule.update(float(score)):
            return step
    return -1


def step_auroc(familiar: np.ndarray, unfamiliar: np.ndarray) -> float:
    """Area under the ROC curve for telling unfamiliar steps from familiar ones by score.

    The chance that a random unfamiliar step scores higher than a random familiar one (ties
    count half): 0.5 is no better than guessing, 1.0 separates them perfectly.
    """
    familiar = np.asarray(familiar, dtype=np.float64).ravel()
    unfamiliar = np.asarray(unfamiliar, dtype=np.float64).ravel()
    if familiar.size == 0 or unfamiliar.size == 0:
        raise ValueError("both groups need at least one score")
    ranks = rankdata(np.concatenate([familiar, unfamiliar]))
    rank_sum = ranks[familiar.size :].sum()
    return float(
        (rank_sum - unfamiliar.size * (unfamiliar.size + 1) / 2) / (familiar.size * unfamiliar.size)
    )


def family_summary(
    results: Sequence[ConditionResult],
    threshold: float | None,
    consecutive: int,
    opening_steps: int = 0,
) -> dict[str, dict]:
    """Per look family: success rate with its Wilson interval and, given a threshold, the share
    of attempts in which the monitor fires and the median step at which it first fires."""
    summary = {}
    for family in dict.fromkeys(r.family for r in results):
        mine = [r for r in results if r.family == family]
        successes = sum(r.success for r in mine)
        rate = wilson_interval(successes, len(mine))
        row = {
            "attempts": len(mine),
            "successes": successes,
            "success_rate": rate.estimate,
            "success_interval": [rate.low, rate.high],
        }
        if threshold is not None:
            fires = [first_fire_step(r.scores, threshold, consecutive, opening_steps) for r in mine]
            fired = [step for step in fires if step >= 0]
            row["fire_rate"] = len(fired) / len(mine)
            row["median_first_fire_step"] = float(np.median(fired)) if fired else None
            in_failures = [step >= 0 for r, step in zip(mine, fires, strict=True) if not r.success]
            row["fire_rate_in_failures"] = float(np.mean(in_failures)) if in_failures else None
        summary[family] = row
    return summary
