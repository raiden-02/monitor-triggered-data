"""Collection runs: the condition sequence, exact budgets, worker-count independence, takeovers,
and the expert's reruns from the start."""

from __future__ import annotations

from collections import Counter
from functools import partial

import numpy as np
import pytest

from mtd.collect import (
    MonitorTakeover,
    RandomTimeTakeover,
    collect,
    collection_conditions,
    collection_summary,
    cut_attempt,
    expert_step_count,
    spend_budget,
)
from mtd.dataset import ACTOR_EXPERT, DatasetReader, DatasetWriter, TrainingWindows
from mtd.looks import FAMILIES
from mtd.rollout import run_attempt
from mtd.seeds import TRAINING
from stubs import StubEnv, StubMonitor, StubPolicy

# Finishes 25 to 31 steps in; long enough for a takeover after the opening steps.
make_env = partial(StubEnv, horizon=40, done_after=25)


def _expert_attempt(condition):
    return run_attempt(
        make_env(), condition.seed, condition.look, method="whole", expert_noise_std=0.0
    )


def test_condition_sequence_is_one_in_six_training_look_then_each_family():
    conditions = collection_conditions(0, 60)
    families = [c.family for c in conditions]
    assert families[:6] == [TRAINING, *FAMILIES]
    assert Counter(families) == dict.fromkeys([TRAINING, *FAMILIES], 10)
    assert len({c.seed for c in conditions}) == 60
    # A longer sequence starts with the shorter one, so methods share their first conditions.
    assert [c.to_dict() for c in collection_conditions(0, 7)[:6]] == [
        c.to_dict() for c in conditions[:6]
    ]
    assert {c.seed for c in collection_conditions(1, 6)}.isdisjoint(c.seed for c in conditions)


def test_budget_is_spent_exactly_and_the_last_attempt_is_cut():
    attempts = [(c, _expert_attempt(c)) for c in collection_conditions(0, 10)]
    lengths = [expert_step_count(a) for _, a in attempts]
    budget = lengths[0] + lengths[1] + 5
    taken = list(spend_budget(attempts, budget))
    assert len(taken) == 3
    assert [expert_step_count(a) for _, a in taken] == [lengths[0], lengths[1], 5]
    assert [a.info.cut for _, a in taken] == [False, False, True]
    # The cut attempt keeps its first expert steps and its outcome.
    np.testing.assert_array_equal(taken[2][1].actions, attempts[2][1].actions[:5])
    assert taken[2][1].info.success == attempts[2][1].info.success


def test_budget_that_ends_on_an_attempt_boundary_cuts_nothing():
    attempts = [(c, _expert_attempt(c)) for c in collection_conditions(0, 4)]
    budget = sum(expert_step_count(a) for _, a in attempts[:2])
    taken = list(spend_budget(attempts, budget))
    assert len(taken) == 2 and not any(a.info.cut for _, a in taken)


def test_running_out_of_conditions_is_an_error():
    attempts = [(c, _expert_attempt(c)) for c in collection_conditions(0, 2)]
    with pytest.raises(RuntimeError, match="ran out"):
        list(spend_budget(attempts, 10_000))


def test_cut_needs_a_partial_expert_suffix():
    attempt = _expert_attempt(collection_conditions(0, 1)[0])
    with pytest.raises(ValueError):
        cut_attempt(attempt, expert_step_count(attempt))
    with pytest.raises(ValueError):
        cut_attempt(attempt, 0)


def _random_time_run(workers: int, budget: int = 120):
    return list(
        collect(
            collection_conditions(0, 100),
            budget,
            method="random_time",
            expert_noise_std=0.05,
            make_env=make_env,
            make_policy=StubPolicy,
            takeover=RandomTimeTakeover(0.5, (2, 10, 30)),
            workers=workers,
        )
    )


def test_collection_does_not_depend_on_the_number_of_workers():
    one = _random_time_run(workers=1)
    three = _random_time_run(workers=3)
    assert [c.seed for c, _ in one] == [c.seed for c, _ in three]
    for (_, a), (_, b) in zip(one, three, strict=True):
        assert repr(a.info) == repr(b.info)  # repr, because NaN thresholds never compare equal
        np.testing.assert_array_equal(a.actions, b.actions)
        np.testing.assert_array_equal(a.actor, b.actor)
    assert sum(expert_step_count(a) for _, a in one) == 120


def test_collected_file_gives_exactly_budget_training_windows(tmp_path):
    budget = 150
    records = list(
        collect(
            collection_conditions(0, 100),
            budget,
            method="whole",
            expert_noise_std=0.05,
            make_env=make_env,
            workers=2,
        )
    )
    path = tmp_path / "whole.hdf5"
    with DatasetWriter(path, "whole-test", {"budget": budget}) as writer:
        for _, attempt in records:
            writer.add(attempt)
    with DatasetReader(path) as reader:
        assert reader.expert_step_count() == budget
        assert reader.info(reader.attempt_names()[-1]).cut
    windows = TrainingWindows([path])
    assert len(windows) == budget
    assert windows.trace(len(windows) - 1).info.cut


def test_monitor_takeover_waits_for_the_opening_steps():
    # StubMonitor scores a step by its number, so scores pass 5.5 from step 6, but the rule
    # only counts from step 16: three steps in a row above means a takeover at step 18.
    records = list(
        collect(
            collection_conditions(0, 10),
            40,
            method="failure_monitor",
            expert_noise_std=0.0,
            make_env=make_env,
            make_policy=StubPolicy,
            make_monitor=partial(StubMonitor, 5.5),
            takeover=MonitorTakeover(consecutive=3, opening_steps=16),
            workers=1,
        )
    )
    first = records[0][1]
    assert first.info.takeover_step == 18
    assert first.info.threshold == 5.5 and first.info.monitor_version == "stub-monitor"
    assert (first.actor[18:] == ACTOR_EXPERT).all() and not first.actor[:18].any()


def test_random_time_takes_over_in_the_given_share_at_the_given_steps():
    takeover = RandomTimeTakeover(0.3, (17, 40, 95))
    drawn = [takeover.step(seed) for seed in range(4000)]
    taken = [step for step in drawn if step >= 0]
    assert abs(len(taken) / len(drawn) - 0.3) < 0.03
    assert set(taken) == {17, 40, 95}
    assert drawn == [takeover.step(seed) for seed in range(4000)]
    assert all(RandomTimeTakeover(0.0, ()).step(seed) == -1 for seed in range(100))


def test_random_time_records_nothing_when_the_policy_finishes_first():
    # StubEnv finishes by step 31 at the latest, before the drawn step 35.
    condition = collection_conditions(0, 1)[0]
    rule = RandomTimeTakeover(1.0, (35,)).rule(condition.seed, None)
    attempt = run_attempt(
        make_env(),
        condition.seed,
        condition.look,
        method="random_time",
        expert_noise_std=0.0,
        policy=StubPolicy(),
        takeover=rule,
    )
    assert attempt.info.takeover_step == -1 and expert_step_count(attempt) == 0


def test_collect_rejects_programs_that_do_not_fit_the_method():
    conditions = collection_conditions(0, 1)
    with pytest.raises(ValueError):
        next(
            collect(
                conditions,
                10,
                method="whole",
                expert_noise_std=0.0,
                make_env=make_env,
                make_policy=StubPolicy,
            )
        )
    with pytest.raises(ValueError):
        next(
            collect(
                conditions,
                10,
                method="novelty_monitor",
                expert_noise_std=0.0,
                make_env=make_env,
                make_policy=StubPolicy,
                takeover=MonitorTakeover(3, 0),
            )
        )


def test_summary_counts_takeovers_steps_and_outcomes():
    records = []
    for condition in collection_conditions(0, 12):
        attempt = run_attempt(
            make_env(),
            condition.seed,
            condition.look,
            method="random_time",
            expert_noise_std=0.0,
            policy=StubPolicy(),
            takeover=RandomTimeTakeover(0.5, (5,)).rule(condition.seed, None),
        )
        records.append((condition, attempt.info, expert_step_count(attempt)))
    summary = collection_summary(records)
    taken = [info for _, info, _ in records if info.takeover_step >= 0]
    assert summary["conditions_used"] == 12
    assert summary["attempts_with_takeover"] == len(taken)
    assert summary["takeover_steps"] == [5] * len(taken)
    assert summary["expert_steps"] == sum(s for *_, s in records)
    assert sum(f["expert_steps"] for f in summary["by_family"].values()) == summary["expert_steps"]
    assert summary["by_family"][TRAINING]["conditions"] == 2
    assert summary["attempts_without_takeover"] + len(taken) == 12
    assert summary["fired_step"] is None and summary["fired_steps"] == []


# StubMonitor scores a step by its number: above 24.5 from step 25, so with the rule counting
# three steps in a row it fires at step 27 in every attempt that is still running then. StubEnv
# finishes after seed % 7 + 25 steps, so it fires for seeds with seed % 7 >= 3 and not for others.
_RESTART_THRESHOLD = 24.5
_RESTART_FIRES_AT = 27
# Ends inside an attempt the monitor fired in, so the last attempt is cut.
_RESTART_BUDGET = 150


def _restart_run(workers: int):
    return list(
        collect(
            collection_conditions(0, 100),
            _RESTART_BUDGET,
            method="failure_restart",
            expert_noise_std=0.05,
            make_env=make_env,
            make_policy=StubPolicy,
            make_monitor=partial(StubMonitor, _RESTART_THRESHOLD),
            takeover=MonitorTakeover(consecutive=3, opening_steps=16),
            workers=workers,
        )
    )


@pytest.fixture(scope="module")
def restart_records():
    """One failure_restart run with a single worker, shared because starting workers is slow."""
    return _restart_run(workers=1)


def test_restart_stores_the_whole_attempt_when_the_monitor_fires(restart_records):
    fired = [(c, a) for c, a in restart_records[:-1] if a.info.fired_step >= 0]
    assert fired
    for condition, attempt in fired:
        assert condition.seed % 7 >= 3
        whole = run_attempt(
            make_env(), condition.seed, condition.look, method="whole", expert_noise_std=0.05
        )
        for key in ("images", "proprio", "actions", "actor", "monitor_score"):
            np.testing.assert_array_equal(getattr(attempt, key), getattr(whole, key))
        assert (attempt.actor == ACTOR_EXPERT).all()
        assert np.isnan(attempt.monitor_score).all()
        info = attempt.info
        assert info.takeover_step == 0 and info.fired_step == _RESTART_FIRES_AT
        assert info.method == "failure_restart" and info.success == whole.info.success
        assert info.policy_version == "stub-policy" and info.monitor_version == "stub-monitor"
        assert info.threshold == _RESTART_THRESHOLD


def test_restart_stores_the_policy_attempt_when_the_monitor_does_not_fire(restart_records):
    quiet = [(c, a) for c, a in restart_records if a.info.fired_step < 0]
    assert quiet
    for condition, attempt in quiet:
        assert condition.seed % 7 < 3
        assert attempt.info.takeover_step == -1 and expert_step_count(attempt) == 0
        assert attempt.info.method == "failure_restart"
        assert attempt.info.threshold == _RESTART_THRESHOLD
        assert not np.isnan(attempt.monitor_score[16:]).any()


def test_restart_spends_the_budget_exactly_and_cuts_the_last_attempt(restart_records, tmp_path):
    assert sum(expert_step_count(a) for _, a in restart_records) == _RESTART_BUDGET
    last = restart_records[-1][1]
    assert last.info.cut and last.info.fired_step == _RESTART_FIRES_AT
    assert not any(a.info.cut for _, a in restart_records[:-1])
    path = tmp_path / "restart.hdf5"
    with DatasetWriter(path, "restart-test", {"budget": _RESTART_BUDGET}) as writer:
        for _, attempt in restart_records:
            writer.add(attempt)
    with DatasetReader(path) as reader:
        assert reader.expert_step_count() == _RESTART_BUDGET
        assert [reader.info(n).fired_step for n in reader.attempt_names()] == [
            a.info.fired_step for _, a in restart_records
        ]
    assert len(TrainingWindows([path])) == _RESTART_BUDGET


def test_restart_does_not_depend_on_the_number_of_workers(restart_records):
    three = _restart_run(workers=3)
    assert [c.seed for c, _ in restart_records] == [c.seed for c, _ in three]
    for (_, a), (_, b) in zip(restart_records, three, strict=True):
        assert repr(a.info) == repr(b.info)
        np.testing.assert_array_equal(a.actions, b.actions)
        np.testing.assert_array_equal(a.actor, b.actor)


def test_restart_needs_a_monitor():
    with pytest.raises(ValueError, match="monitor"):
        next(
            collect(
                collection_conditions(0, 1),
                10,
                method="failure_restart",
                expert_noise_std=0.0,
                make_env=make_env,
                make_policy=StubPolicy,
                takeover=MonitorTakeover(3, 16),
            )
        )


def test_summary_lists_the_steps_at_which_the_monitor_fired(restart_records):
    summary = collection_summary([(c, a.info, expert_step_count(a)) for c, a in restart_records])
    reruns = [a for _, a in restart_records if a.info.fired_step >= 0]
    assert summary["attempts_with_takeover"] == len(reruns)
    assert summary["takeover_steps"] == [0] * len(reruns)
    assert summary["fired_steps"] == [_RESTART_FIRES_AT] * len(reruns)
    assert summary["fired_step"]["count"] == len(reruns)
    assert summary["fired_step"]["median"] == _RESTART_FIRES_AT
    assert summary["expert_steps"] == _RESTART_BUDGET
    assert summary["attempts_without_takeover"] == len(restart_records) - len(reruns)
