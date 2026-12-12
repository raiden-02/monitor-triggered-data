"""The attempt loop: who drives, takeover, monitor scores, endings, and what gets recorded."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mtd.contract import ACTION_DIM, CAMERAS, IMAGE_SIZE, PROPRIO_DIM, Obs
from mtd.dataset import ACTOR_EXPERT, ACTOR_POLICY, DatasetReader, DatasetWriter
from mtd.env import ArmEnv
from mtd.looks import Look
from mtd.policy.runner import BatchedPolicyRunner, PolicyRunner
from mtd.rollout import recorded_features, run_attempt
from stubs import StubEnv, StubMonitor, StubPolicy, untrained_checkpoint

TRAINING_LOOK = Look.training()


def test_expert_drives_whole_attempt_until_success():
    env = StubEnv(done_after=10)
    attempt = run_attempt(env, 3, TRAINING_LOOK, method="base", expert_noise_std=0.05)
    assert len(attempt.actor) == 3 % 7 + 10
    assert (attempt.actor == ACTOR_EXPERT).all()
    assert attempt.info.takeover_step == 0
    assert attempt.info.success
    assert np.isnan(attempt.monitor_score).all()
    assert attempt.info.policy_version == "" and attempt.info.monitor_version == ""


def test_attempt_ends_at_horizon_without_success():
    env = StubEnv(horizon=25, done_after=None)
    attempt = run_attempt(
        env, 0, TRAINING_LOOK, method="whole", expert_noise_std=0.0, policy=StubPolicy()
    )
    assert len(attempt.actor) == 25
    assert not attempt.info.success
    assert (attempt.actor == ACTOR_POLICY).all()
    assert attempt.info.takeover_step == -1


def test_expert_noise_repeats_from_the_seed():
    first = run_attempt(StubEnv(), 4, TRAINING_LOOK, method="base", expert_noise_std=0.1)
    again = run_attempt(StubEnv(), 4, TRAINING_LOOK, method="base", expert_noise_std=0.1)
    other = run_attempt(StubEnv(), 11, TRAINING_LOOK, method="base", expert_noise_std=0.1)
    np.testing.assert_array_equal(first.actions, again.actions)
    assert not np.array_equal(first.actions[:5], other.actions[:5])


def test_takeover_hands_the_rest_of_the_attempt_to_the_expert():
    env = StubEnv(horizon=40, done_after=None)
    asked: list[tuple[int, float]] = []

    def at_step_six(step: int, score: float) -> bool:
        asked.append((step, score))
        return step == 6

    policy = StubPolicy()
    attempt = run_attempt(
        env,
        1,
        TRAINING_LOOK,
        method="random_time",
        expert_noise_std=0.0,
        policy=policy,
        takeover=at_step_six,
    )
    assert attempt.info.takeover_step == 6
    np.testing.assert_array_equal(attempt.actor[:6], ACTOR_POLICY)
    np.testing.assert_array_equal(attempt.actor[6:], ACTOR_EXPERT)
    # The rule is asked at every policy step and once more at the step it takes over, then never.
    assert [step for step, _ in asked] == list(range(7))
    assert all(np.isnan(score) for _, score in asked)
    assert ("act", 6) not in policy.calls


def test_monitor_scores_policy_steps_and_feeds_the_takeover_rule():
    env = StubEnv(horizon=30, done_after=None)
    monitor = StubMonitor(threshold=5.5)
    seen: list[float] = []

    def fires_above_threshold(step: int, score: float) -> bool:
        seen.append(score)
        return score > monitor.threshold

    policy = StubPolicy()
    attempt = run_attempt(
        env,
        2,
        TRAINING_LOOK,
        method="failure_monitor",
        expert_noise_std=0.0,
        policy=policy,
        takeover=fires_above_threshold,
        monitor=monitor,
    )
    assert attempt.info.takeover_step == 6
    np.testing.assert_array_equal(attempt.monitor_score[:7], np.arange(7, dtype=np.float32))
    assert np.isnan(attempt.monitor_score[7:]).all()
    assert seen == list(range(7))
    assert attempt.info.monitor_version == "stub-monitor"
    assert attempt.info.threshold == 5.5


def test_embed_is_called_before_act_for_the_same_step():
    policy = StubPolicy()
    run_attempt(
        StubEnv(done_after=5),
        0,
        TRAINING_LOOK,
        method="failure_monitor",
        expert_noise_std=0.0,
        policy=policy,
        monitor=StubMonitor(),
    )
    steps = policy.calls[1:]
    assert policy.calls[0] == ("reset", 0)
    assert steps == [(kind, step) for step in range(5) for kind in ("embed", "act")]


def test_monitor_without_threshold_records_nan_threshold():
    attempt = run_attempt(
        StubEnv(done_after=3),
        0,
        TRAINING_LOOK,
        method="failure_monitor",
        expert_noise_std=0.0,
        policy=StubPolicy(),
        monitor=StubMonitor(threshold=None),
    )
    assert np.isnan(attempt.info.threshold)
    np.testing.assert_array_equal(attempt.monitor_score, np.arange(3, dtype=np.float32))


def test_takeover_or_monitor_without_policy_is_refused():
    with pytest.raises(ValueError, match="needs a policy"):
        run_attempt(
            StubEnv(),
            0,
            TRAINING_LOOK,
            method="failure_monitor",
            expert_noise_std=0.0,
            monitor=StubMonitor(),
        )
    with pytest.raises(ValueError, match="needs a policy"):
        run_attempt(
            StubEnv(),
            0,
            TRAINING_LOOK,
            method="failure_monitor",
            expert_noise_std=0.0,
            takeover=lambda step, score: True,
        )


def test_recorded_attempt_round_trips_through_the_dataset(tmp_path):
    attempt = run_attempt(
        StubEnv(horizon=30, done_after=12),
        5,
        TRAINING_LOOK,
        method="failure_monitor",
        expert_noise_std=0.05,
        policy=StubPolicy(),
        takeover=lambda step, score: step >= 4,
        monitor=StubMonitor(),
    )
    path = tmp_path / "data.hdf5"
    with DatasetWriter(path, "v-test", {}) as writer:
        name = writer.add(attempt)
    with DatasetReader(path) as reader:
        loaded = reader.load(name)
        assert reader.expert_step_count() == len(attempt.actor) - 4
    assert loaded.info == attempt.info
    np.testing.assert_array_equal(loaded.images, attempt.images)
    np.testing.assert_array_equal(loaded.actions, attempt.actions)
    np.testing.assert_array_equal(loaded.monitor_score, attempt.monitor_score)
    # The recorded observation at step t is the one the movement at step t was chosen from.
    np.testing.assert_array_equal(loaded.proprio[:, 0], np.arange(len(attempt.actor)))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_recorded_features_match_live_embed(tmp_path):
    checkpoint = tmp_path / "policy.pt"
    untrained_checkpoint(checkpoint)
    rng = np.random.default_rng(0)
    steps = 7
    images = rng.integers(0, 256, (steps, len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
    proprio = rng.uniform(-1, 1, (steps, PROPRIO_DIM)).astype(np.float32)

    live = PolicyRunner(checkpoint)
    live.reset(0)
    expected = []
    for t in range(steps):
        obs = Obs(images=images[t], proprio=proprio[t])
        expected.append(live.embed(obs))
        live.act(obs)
    batched = recorded_features(BatchedPolicyRunner(checkpoint, 1), images, proprio, batch_size=3)
    np.testing.assert_allclose(batched, np.stack(expected), rtol=1e-4, atol=1e-5)


@pytest.mark.slow
def test_expert_and_takeover_in_the_simulator():
    env = ArmEnv("PickPlaceCan", horizon=400)
    try:
        whole = run_attempt(env, 0, TRAINING_LOOK, method="base", expert_noise_std=0.05)
        assert whole.info.success and whole.info.takeover_step == 0
        assert whole.images.shape[1:] == (len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3)

        class StillPolicy(StubPolicy):
            def act(self, obs):
                return np.zeros(ACTION_DIM, np.float32)

        taken = run_attempt(
            env,
            0,
            TRAINING_LOOK,
            method="random_time",
            expert_noise_std=0.05,
            policy=StillPolicy(),
            takeover=lambda step, score: step == 20,
        )
        assert taken.info.takeover_step == 20 and taken.info.success
        np.testing.assert_array_equal(taken.images[0], whole.images[0])
    finally:
        env.close()
