"""The replay check: a replay of the recorded movements must give the recorded hand numbers,
pictures within the tolerance, the recorded length and the recorded outcome."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mtd.contract import ACTION_DIM
from mtd.looks import Look
from mtd.replay import PICTURE_TOLERANCE, Recording, ReplayMismatch, replay
from stubs import StubEnv

SEED = 7  # the stub finishes after SEED % 7 + done_after = 10 steps
VIEW_SIZE = 6


class StubViewEnv(StubEnv):
    """A stub whose view of each state is filled with the state's step number."""

    def render_view(self, size: int) -> np.ndarray:
        return np.full((size, size, 3), self._step, np.uint8)


def record(env: StubEnv, steps: int | None = None) -> Recording:
    """Run the stub with fixed movements until it finishes, or for `steps` steps."""
    obs = env.reset(SEED)
    actions, images, proprio = [], [], []
    done = False
    while not done and len(actions) != (steps or env.horizon):
        action = np.full(ACTION_DIM, 0.1 * len(actions), np.float32)
        actions.append(action)
        images.append(obs.images)
        proprio.append(obs.proprio)
        obs, done = env.step(action)
    return Recording(
        seed=SEED,
        look=Look.training(),
        actions=np.stack(actions),
        images=np.stack(images),
        proprio=np.stack(proprio),
        success=done,
    )


def test_an_exact_replay_passes_and_renders_the_requested_states():
    env = StubViewEnv()
    recording = record(env)
    result = replay(env, recording, VIEW_SIZE, {0, 4, 10})
    assert len(recording.actions) == 10 and recording.success
    assert (result.largest_difference, result.differing_values) == (0, 0)
    assert sorted(result.views) == [0, 4, 10]
    assert (result.views[4] == 4).all() and result.views[4].shape == (VIEW_SIZE, VIEW_SIZE, 3)
    assert (result.end_pictures == 10).all()  # the scene after the last movement


def test_a_one_level_picture_difference_passes_and_is_counted():
    env = StubViewEnv()
    recording = record(env)
    images = recording.images.copy()
    images[3, 1, 5, 5, 0] += PICTURE_TOLERANCE
    images[6, 0, 2, 2, :] += PICTURE_TOLERANCE
    result = replay(env, replace(recording, images=images), VIEW_SIZE, set())
    assert (result.largest_difference, result.differing_values) == (1, 4)


def test_a_larger_picture_difference_raises():
    env = StubViewEnv()
    recording = record(env)
    images = recording.images.copy()
    images[3, 1, 5, 5, 0] += PICTURE_TOLERANCE + 1
    with pytest.raises(ReplayMismatch, match="by 2 at step 3"):
        replay(env, replace(recording, images=images), VIEW_SIZE, set())


def test_any_hand_number_difference_raises():
    env = StubViewEnv()
    recording = record(env)
    proprio = recording.proprio.copy()
    proprio[5, 4] = np.nextafter(proprio[5, 4], np.float32(1))
    with pytest.raises(ReplayMismatch, match="hand numbers differ .* step 5"):
        replay(env, replace(recording, proprio=proprio), VIEW_SIZE, set())


def test_a_wrong_outcome_raises():
    env = StubViewEnv()
    recording = record(env)
    with pytest.raises(ReplayMismatch, match="the replay passed"):
        replay(env, replace(recording, success=False), VIEW_SIZE, set())


def test_a_replay_that_finishes_early_raises():
    env = StubViewEnv()
    recording = record(env)
    longer = replace(
        recording,
        actions=np.concatenate([recording.actions, recording.actions[-1:]]),
        images=np.concatenate([recording.images, recording.images[-1:]]),
        proprio=np.concatenate([recording.proprio, recording.proprio[-1:]]),
    )
    with pytest.raises(ReplayMismatch, match="finished at step 9 of 11"):
        replay(env, longer, VIEW_SIZE, set())


def test_a_failed_attempt_must_run_to_the_horizon():
    env = StubViewEnv(done_after=None)
    assert replay(env, record(env), VIEW_SIZE, set()).differing_values == 0
    with pytest.raises(ReplayMismatch, match="before the horizon"):
        replay(env, record(env, steps=12), VIEW_SIZE, set())
