"""The scripted expert finishes attempts from reset and after a disturbance, within bounds."""

from __future__ import annotations

import numpy as np
import pytest

from mtd.contract import ACTION_DIM, PrivilegedState
from mtd.expert import ScriptedExpert

HORIZON = 400


def _state(**overrides: np.ndarray) -> PrivilegedState:
    """A hand above a cube on the table, gripper half open."""
    values = {
        "object_pos": np.array([0.02, -0.03, 0.83]),
        "object_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "hand_pos": np.array([-0.09, 0.0, 1.02]),
        "hand_quat": np.array([0.998, 0.0, 0.07, 0.0]),
        "finger_qpos": np.array([0.021, -0.021]),
        "goal_pos": np.array([0.02, -0.03, 0.87]),
    }
    values.update(overrides)
    return PrivilegedState(**values)


def _run(env, expert: ScriptedExpert, steps: int) -> bool:
    for _ in range(steps):
        _, done = env.step(expert.act(env.privileged_state()))
        if done:
            return True
    return False


def test_unknown_task_is_rejected():
    with pytest.raises(ValueError):
        ScriptedExpert("Stack")


@pytest.mark.parametrize("task", ["Lift", "PickPlaceCan"])
def test_actions_stay_in_range_for_extreme_states(task):
    rng = np.random.default_rng(0)
    expert = ScriptedExpert(task, noise_std=0.5, rng=rng)
    for _ in range(200):
        quat = rng.normal(size=4)
        state = _state(
            object_pos=rng.uniform([-0.5, -0.8, 0.0], [0.5, 0.8, 1.5]),
            object_quat=quat / np.linalg.norm(quat),
            hand_pos=rng.uniform([-0.5, -0.8, 0.6], [0.5, 0.8, 1.5]),
            finger_qpos=np.array([1.0, -1.0]) * rng.uniform(0.0, 0.04),
        )
        action = expert.act(state)
        assert action.shape == (ACTION_DIM,)
        assert np.all(np.abs(action) <= 1.0)


def test_same_state_and_seed_give_same_action():
    first = ScriptedExpert("Lift", noise_std=0.1, rng=np.random.default_rng(3))
    second = ScriptedExpert("Lift", noise_std=0.1, rng=np.random.default_rng(3))
    for _ in range(5):
        np.testing.assert_array_equal(first.act(_state()), second.act(_state()))


def test_noise_changes_the_movement_but_not_the_gripper():
    quiet = ScriptedExpert("Lift").act(_state())
    noisy = ScriptedExpert("Lift", noise_std=0.2, rng=np.random.default_rng(1)).act(_state())
    assert not np.allclose(quiet[:6], noisy[:6])
    assert quiet[6] == noisy[6]


def test_closed_gripper_away_from_object_opens_and_rises_first():
    low_and_closed = _state(
        hand_pos=np.array([0.2, 0.15, 0.84]), finger_qpos=np.array([0.001, -0.001])
    )
    action = ScriptedExpert("Lift").act(low_and_closed)
    assert action[6] == -1.0  # open
    assert action[2] > 0.0  # go up
    assert np.allclose(action[:2], 0.0)  # not sideways while this low


@pytest.mark.slow
@pytest.mark.parametrize("task", ["Lift", "PickPlaceCan"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_succeeds_from_reset(task, seed):
    from mtd.env import ArmEnv

    env = ArmEnv(task, HORIZON)
    try:
        env.reset(seed)
        assert _run(env, ScriptedExpert(task), HORIZON)
    finally:
        env.close()


@pytest.mark.slow
@pytest.mark.parametrize("task", ["Lift", "PickPlaceCan"])
def test_succeeds_after_a_disturbance(task):
    """Close the gripper early, wander sideways and down, then hand over to the expert."""
    from mtd.env import ArmEnv

    disturbance = np.zeros(ACTION_DIM)
    disturbance[:3] = [0.4, 0.3, -0.5]
    disturbance[6] = 1.0
    env = ArmEnv(task, HORIZON)
    try:
        env.reset(5)
        for _ in range(25):
            env.step(disturbance)
        assert _run(env, ScriptedExpert(task), HORIZON - 25)
    finally:
        env.close()
