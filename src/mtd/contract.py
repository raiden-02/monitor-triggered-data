"""Shapes and names shared by every module.

The policy sees an `Obs`. The expert sees a `PrivilegedState`, which holds true simulator
values that a real robot would not have.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CAMERAS: tuple[str, ...] = ("agentview", "robot0_eye_in_hand")
IMAGE_SIZE = 84
CONTROL_HZ = 20

# Hand movement for one control step: dx, dy, dz, droll, dpitch, dyaw, gripper.
# Each value is in [-1, 1]. Gripper: -1 opens, +1 closes.
ACTION_DIM = 7

# Hand position (3), hand orientation quaternion xyzw (4), finger joint positions (2).
PROPRIO_DIM = 9

TASKS: tuple[str, ...] = ("PickPlaceCan", "Lift")


@dataclass(frozen=True)
class Obs:
    """What the policy and the monitor are allowed to see at one control step."""

    images: np.ndarray  # (len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3) uint8, upright, RGB
    proprio: np.ndarray  # (PROPRIO_DIM,) float32


@dataclass(frozen=True)
class PrivilegedState:
    """True simulator values, for the scripted expert only."""

    object_pos: np.ndarray  # (3,) world position of the object to move
    object_quat: np.ndarray  # (4,) xyzw
    hand_pos: np.ndarray  # (3,)
    hand_quat: np.ndarray  # (4,) xyzw
    finger_qpos: np.ndarray  # (2,)
    goal_pos: np.ndarray  # (3,) where the object must end up
