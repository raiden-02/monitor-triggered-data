"""Collection runs: recording expert steps with one collection method until a budget is spent.

Every method walks the same fixed sequence of starting conditions for a study seed
(`collection_conditions`): one condition in six is in the training look, and the other five in
six cycle through the five unfamiliar look families, collect split. A method uses as many
conditions from the start of the sequence as it needs to spend its budget.

How each method decides when the expert drives. The first four are the planned methods of
protocol section 3; failure_restart is specified in the protocol's last section.

- whole: the expert drives every attempt from step 0.
- novelty_monitor, failure_monitor: the policy drives, the monitor scores every step, and when
  the firing rule fires (at the novelty or the failure threshold) the expert takes over and
  drives to the end of the attempt.
- random_time: the policy drives; for each condition a draw decides whether and at which step
  the expert takes over (`RandomTimeTakeover`).
- failure_restart: the policy drives with the monitor at the failure threshold, as in
  failure_monitor. When the firing rule fires, the policy's attempt is discarded and the expert
  drives the same condition from step 0; that attempt, the one whole records for the condition,
  is stored with the step at which the monitor fired (`AttemptInfo.fired_step`).

An attempt in which the expert never took over adds nothing to the budget but is still stored,
so every condition used can be traced. The budget is counted in expert steps and spent exactly:
the last attempt keeps only the expert steps that fit and is marked as cut.

Attempts run in worker processes. A condition's attempt depends only on the condition (the
environment, the expert's noise, the policy's sampling and the random takeover are all seeded
from it), and attempts are accepted strictly in sequence order, so the result is the same for
any number of workers.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, replace
from multiprocessing import get_context

import numpy as np

from mtd.dataset import ACTOR_EXPERT, Attempt, AttemptInfo, first_expert_step
from mtd.evaluate import MAX_WORKERS
from mtd.looks import FAMILIES
from mtd.monitor import FiringRule
from mtd.rollout import Env, Policy, TakeoverRule, run_attempt
from mtd.seeds import TRAINING, Condition, condition_look, stage_seed
from mtd.stats import quartiles

# The planned methods of protocol section 3.
COLLECTION_METHODS: tuple[str, ...] = ("whole", "novelty_monitor", "failure_monitor", "random_time")
# Methods the protocol's last section adds to the planned ones. Their comparisons are reported
# apart from the planned comparisons.
ADDED_METHODS: tuple[str, ...] = ("failure_restart",)
ALL_METHODS: tuple[str, ...] = (*COLLECTION_METHODS, *ADDED_METHODS)
# The methods that run a monitor, and the threshold kind each one runs it at.
MONITOR_METHODS: dict[str, str] = {
    "novelty_monitor": "novelty",
    "failure_monitor": "failure",
    "failure_restart": "failure",
}

# The family of each position in one cycle of the condition sequence: one training-look
# condition, then one per unfamiliar family (protocol section 5: one in six in the training look).
_CYCLE: tuple[str, ...] = (TRAINING, *FAMILIES)
# Separates the random-time draw from every other random stream seeded with the condition's seed.
_RANDOM_TIME_STREAM = 0x7A4E
# Conditions handed to the workers ahead of the one being accepted, per worker.
_LOOKAHEAD_PER_WORKER = 2


def collection_conditions(study_seed: int, count: int) -> list[Condition]:
    """The first `count` conditions of the study seed's collection sequence."""
    conditions = []
    for index in range(count):
        seed = stage_seed(study_seed, "collect", index)
        family = _CYCLE[index % len(_CYCLE)]
        conditions.append(Condition(seed, family, condition_look(seed, family, "collect")))
    return conditions


@dataclass(frozen=True)
class MonitorTakeover:
    """The expert takes over when the firing rule fires on the monitor's scores."""

    consecutive: int
    opening_steps: int

    def rule(self, seed: int, threshold: float | None) -> TakeoverRule:
        """A fresh firing rule for one attempt at the monitor's threshold."""
        if threshold is None:
            raise ValueError("a monitor takeover needs a monitor with a threshold")
        firing = FiringRule(threshold, self.consecutive, self.opening_steps)
        return lambda step, score: firing.update(score)


@dataclass(frozen=True)
class RandomTimeTakeover:
    """The expert takes over in a share of attempts, at steps drawn from a list.

    The control for the failure monitor: `share` is the share of its attempts that had a
    takeover and `steps` are its takeover steps, so this method takes over as often and as
    early, but in attempts and at moments the monitor did not choose.
    """

    share: float
    steps: tuple[int, ...]

    def __post_init__(self) -> None:
        if not 0.0 <= self.share <= 1.0:
            raise ValueError("share must be between 0 and 1")
        if self.share > 0 and not self.steps:
            raise ValueError("a positive share needs takeover steps to draw from")

    def step(self, seed: int) -> int:
        """The drawn takeover step for the condition with this seed, or -1 for no takeover."""
        rng = np.random.default_rng([_RANDOM_TIME_STREAM, seed])
        if rng.random() >= self.share:
            return -1
        return int(self.steps[rng.integers(len(self.steps))])

    def rule(self, seed: int, threshold: float | None) -> TakeoverRule | None:
        """Takes over at the drawn step; None when this condition has no takeover."""
        drawn = self.step(seed)
        if drawn < 0:
            return None
        return lambda step, score: step >= drawn


Takeover = MonitorTakeover | RandomTimeTakeover


def expert_step_count(attempt: Attempt) -> int:
    """Expert steps in one attempt: what it adds to the budget."""
    return int((attempt.actor == ACTOR_EXPERT).sum())


def cut_attempt(attempt: Attempt, expert_steps: int) -> Attempt:
    """The attempt up to its first `expert_steps` expert steps, marked as cut."""
    takeover = first_expert_step(attempt.actor)
    if takeover < 0 or not 0 < expert_steps < expert_step_count(attempt):
        raise ValueError("a cut keeps some, but not all, of an attempt's expert steps")
    end = takeover + expert_steps
    return Attempt(
        info=replace(attempt.info, cut=True),
        images=attempt.images[:end],
        proprio=attempt.proprio[:end],
        actions=attempt.actions[:end],
        actor=attempt.actor[:end],
        monitor_score=attempt.monitor_score[:end],
    )


def spend_budget(
    attempts: Iterable[tuple[Condition, Attempt]], budget: int
) -> Iterator[tuple[Condition, Attempt]]:
    """Pass attempts on in order until their expert steps add up to exactly `budget`.

    The attempt that would overshoot is cut to the steps that fit, and nothing after it is
    taken. Raises RuntimeError if the attempts run out first.
    """
    if budget < 1:
        raise ValueError("budget must be at least one expert step")
    spent = 0
    for condition, attempt in attempts:
        steps = expert_step_count(attempt)
        if spent + steps > budget:
            attempt, steps = cut_attempt(attempt, budget - spent), budget - spent
        spent += steps
        yield condition, attempt
        if spent == budget:
            return
    raise RuntimeError(f"conditions ran out with {spent} of {budget} expert steps spent")


_worker: dict = {}


def _start_worker(
    method: str,
    expert_noise_std: float,
    make_env: Callable[[], Env],
    make_policy: Callable[[], Policy] | None,
    make_monitor: Callable[[], object] | None,
    takeover: Takeover | None,
) -> None:
    _worker["method"] = method
    _worker["expert_noise_std"] = expert_noise_std
    _worker["env"] = make_env()
    _worker["policy"] = make_policy() if make_policy is not None else None
    _worker["monitor"] = make_monitor() if make_monitor is not None else None
    _worker["takeover"] = takeover


def _run_condition(condition: Condition) -> Attempt:
    monitor = _worker["monitor"]
    takeover = _worker["takeover"]
    threshold = monitor.threshold if monitor is not None else None
    attempt = run_attempt(
        _worker["env"],
        condition.seed,
        condition.look,
        method=_worker["method"],
        expert_noise_std=_worker["expert_noise_std"],
        policy=_worker["policy"],
        takeover=takeover.rule(condition.seed, threshold) if takeover is not None else None,
        monitor=monitor,
    )
    if _worker["method"] == "failure_restart" and attempt.info.takeover_step >= 0:
        # run_attempt lets the expert finish the policy's attempt after the monitor fires. Those
        # steps are discarded with the rest of it: the cost is simulator time only.
        return _rerun_from_start(condition, attempt)
    return attempt


def _rerun_from_start(condition: Condition, fired: Attempt) -> Attempt:
    """The expert's attempt on `condition` from step 0, stored in place of `fired`.

    Its steps are the ones whole records for the condition (same seed, look and expert noise).
    Its attributes name the policy, monitor and threshold whose firing selected the condition,
    and the step at which the monitor fired.
    """
    rerun = run_attempt(
        _worker["env"],
        condition.seed,
        condition.look,
        method=fired.info.method,
        expert_noise_std=_worker["expert_noise_std"],
    )
    info = replace(
        rerun.info,
        policy_version=fired.info.policy_version,
        monitor_version=fired.info.monitor_version,
        threshold=fired.info.threshold,
        fired_step=fired.info.takeover_step,
    )
    return replace(rerun, info=info)


def _in_order(
    pool: ProcessPoolExecutor, conditions: Sequence[Condition], lookahead: int
) -> Iterator[tuple[Condition, Attempt]]:
    """Attempts for `conditions` in sequence order, keeping `lookahead` of them in flight."""
    upcoming = iter(conditions)
    pending: deque[tuple[Condition, Future]] = deque()
    for condition in upcoming:
        pending.append((condition, pool.submit(_run_condition, condition)))
        if len(pending) == lookahead:
            break
    while pending:
        condition, future = pending.popleft()
        attempt = future.result()
        following = next(upcoming, None)
        if following is not None:
            pending.append((following, pool.submit(_run_condition, following)))
        yield condition, attempt


def collect(
    conditions: Sequence[Condition],
    budget: int,
    *,
    method: str,
    expert_noise_std: float,
    make_env: Callable[[], Env],
    make_policy: Callable[[], Policy] | None = None,
    make_monitor: Callable[[], object] | None = None,
    takeover: Takeover | None = None,
    workers: int = MAX_WORKERS,
) -> Iterator[tuple[Condition, Attempt]]:
    """Run `method` on `conditions` in order and yield (condition, attempt) until `budget`
    expert steps are spent; the last attempt may be cut (`spend_budget`).

    whole needs no policy; the other methods need `make_policy` and a `takeover`, and the
    monitor methods (`MONITOR_METHODS`) also `make_monitor` (a monitor with its threshold set).
    The factories are called once in every worker process, so they must be picklable.
    """
    if method not in ALL_METHODS:
        raise ValueError(f"unknown method {method!r}, expected one of {ALL_METHODS}")
    if (method == "whole") != (make_policy is None) or (method == "whole") != (takeover is None):
        raise ValueError(
            "whole runs the expert alone; every other method needs a policy and a takeover"
        )
    if (method in MONITOR_METHODS) != (make_monitor is not None):
        raise ValueError("exactly the monitor methods need a monitor")
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}")
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=_start_worker,
        initargs=(method, expert_noise_std, make_env, make_policy, make_monitor, takeover),
    )
    try:
        attempts = _in_order(pool, conditions, workers * _LOOKAHEAD_PER_WORKER)
        yield from spend_budget(attempts, budget)
    finally:
        # Conditions started beyond the budget are not needed.
        pool.shutdown(wait=True, cancel_futures=True)


def collection_summary(records: Sequence[tuple[Condition, AttemptInfo, int]]) -> dict:
    """What one collection run used and recorded.

    `records` holds, per accepted attempt in order, its condition, its attributes and the expert
    steps it stored. A cut attempt counts its stored expert steps; its outcome is that of the
    whole attempt as run. An expert rerun from step 0 counts as a takeover at step 0, and the
    steps at which the monitor fired in the policy's runs of those conditions are listed apart
    (`fired_step`; None and an empty list when no attempt is a rerun).
    """
    with_takeover = [info for _, info, _ in records if info.takeover_step >= 0]
    without_takeover = [info for _, info, _ in records if info.takeover_step < 0]
    by_family = {}
    for family in _CYCLE:
        mine = [(info, steps) for c, info, steps in records if c.family == family]
        by_family[family] = {
            "conditions": len(mine),
            "takeovers": sum(info.takeover_step >= 0 for info, _ in mine),
            "expert_steps": sum(steps for _, steps in mine),
        }
    takeover_steps = [info.takeover_step for info in with_takeover]
    fired_steps = [info.fired_step for _, info, _ in records if info.fired_step >= 0]
    return {
        "conditions_used": len(records),
        "attempts_with_takeover": len(with_takeover),
        "takeover_share": len(with_takeover) / len(records),
        "expert_steps": sum(steps for *_, steps in records),
        "cut_attempts": sum(info.cut for _, info, _ in records),
        "by_family": by_family,
        "takeover_step": quartiles(takeover_steps),
        "takeover_steps": takeover_steps,
        "fired_step": quartiles(fired_steps),
        "fired_steps": fired_steps,
        "expert_successes_after_takeover": sum(info.success for info in with_takeover),
        "expert_success_share_after_takeover": (
            float(np.mean([info.success for info in with_takeover])) if with_takeover else None
        ),
        "attempts_without_takeover": len(without_takeover),
        "policy_successes_without_takeover": sum(info.success for info in without_takeover),
    }
