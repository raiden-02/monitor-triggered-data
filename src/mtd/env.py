"""The simulated arm: one task, two cameras, repeatable resets."""

from __future__ import annotations

import numpy as np
import robosuite

from mtd.contract import ACTION_DIM, CAMERAS, CONTROL_HZ, IMAGE_SIZE, TASKS, Obs, PrivilegedState

# The cube counts as lifted this far above its starting height (robosuite's own success margin).
_LIFT_GOAL_HEIGHT = 0.04


class ArmEnv:
    """A Franka Panda arm doing one robosuite task, observed through `CAMERAS`.

    `reset(seed)` puts the object in the same place for the same seed, so two policies can be
    tested on identical starting conditions.
    """

    def __init__(self, task: str = "PickPlaceCan", horizon: int = 400) -> None:
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}, expected one of {TASKS}")
        self.task = task
        self.horizon = horizon
        self._env = robosuite.make(
            task,
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=list(CAMERAS),
            camera_heights=IMAGE_SIZE,
            camera_widths=IMAGE_SIZE,
            control_freq=CONTROL_HZ,
            horizon=horizon,
            ignore_done=True,
            reward_shaping=False,
        )
        if self._env.action_dim != ACTION_DIM:
            raise RuntimeError(f"expected {ACTION_DIM} action values, got {self._env.action_dim}")
        self._lift_start_height = 0.0

    def reset(self, seed: int) -> Obs:
        # The object placement sampler keeps a reference to this generator, so it is reseeded
        # in place rather than replaced.
        self._env.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
        raw = self._env.reset()
        if self.task == "Lift":
            self._lift_start_height = float(self._object_pos()[2])
        return self._to_obs(raw)

    def step(self, action: np.ndarray) -> tuple[Obs, bool]:
        """Apply one hand movement. Returns the new observation and whether the task is done."""
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        raw, _, _, _ = self._env.step(action)
        return self._to_obs(raw), bool(self._env._check_success())

    def privileged_state(self) -> PrivilegedState:
        raw = self._env._get_observations()
        return PrivilegedState(
            object_pos=self._object_pos(),
            object_quat=self._object_quat(),
            hand_pos=np.array(raw["robot0_eef_pos"]),
            hand_quat=np.array(raw["robot0_eef_quat"]),
            finger_qpos=np.array(raw["robot0_gripper_qpos"]),
            goal_pos=self._goal_pos(),
        )

    def close(self) -> None:
        self._env.close()

    def _object_body_id(self) -> int:
        if self.task == "Lift":
            return self._env.cube_body_id
        return self._env.obj_body_id["Can"]

    def _object_pos(self) -> np.ndarray:
        return np.array(self._env.sim.data.body_xpos[self._object_body_id()])

    def _object_quat(self) -> np.ndarray:
        wxyz = self._env.sim.data.body_xquat[self._object_body_id()]
        return np.array([wxyz[1], wxyz[2], wxyz[3], wxyz[0]])

    def _goal_pos(self) -> np.ndarray:
        if self.task == "Lift":
            goal = self._object_pos()
            goal[2] = self._lift_start_height + _LIFT_GOAL_HEIGHT
            return goal
        return np.array(self._env.target_bin_placements[self._env.object_to_id["can"]])

    @staticmethod
    def _to_obs(raw: dict) -> Obs:
        # robosuite returns pictures bottom row first.
        images = np.stack([raw[f"{camera}_image"][::-1] for camera in CAMERAS])
        proprio = np.concatenate(
            [raw["robot0_eef_pos"], raw["robot0_eef_quat"], raw["robot0_gripper_qpos"]]
        ).astype(np.float32)
        return Obs(images=np.ascontiguousarray(images), proprio=proprio)
