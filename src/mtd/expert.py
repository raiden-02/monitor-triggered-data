"""A scripted expert that finishes an attempt from whatever state it is handed.

The expert reads the true simulator state (`PrivilegedState`) and decides what to do from that
state alone at every step: is the object held, is the hand above it, is the gripper closed on
nothing, is the hand too low to move sideways. This is what lets it take control at any step of
an attempt started by a policy, not only right after a reset.

It keeps a few small pieces of memory that cannot be read from one state: whether it is
currently closing the gripper (the gripper command is not part of the state), how many steps
the fingers have been closed on the object (so it lifts only once the grasp has settled),
whether the hand counts as lined up above the object (hysteresis, so the decision between
"move sideways" and "go down" cannot flicker from step to step), and where the hand was a few
steps ago (to notice a stuck arm).

A stuck arm happens when a disturbance leaves the arm stretched out with the elbow almost
straight: there, turning the wrist to point down pushes the hand outwards as fast as the
position command pulls it back, and the hand stops short of its target. Joint angles are not
part of the state, so the expert notices the hand standing still while it is asked to move, and
then pulls the hand towards the shoulder for a moment, which bends the elbow again. A wrist joint
at its limit causes the same standstill, so after the first stuck event the expert stops trying
to tilt the hand to point straight down and only turns it about the vertical.

Action scaling (robosuite's default Panda controller, operational-space pose control with
delta inputs): a movement value of 1 asks for a 0.05 m position setpoint offset, which moves the
hand about 0.01 m per control step; a rotation value of 1 asks for a 0.5 rad offset, given as an
axis-angle vector in the robot base frame, whose axes match the world axes. The fingers close
along the hand's own y axis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from mtd.contract import ACTION_DIM, TASKS, PrivilegedState

# Movement value per metre of position error, and the largest movement value used.
_POS_GAIN = 12.0
_FAST = 1.0
_SLOW = 0.5  # close to the object, where a bump would knock it over
# Rotation value per radian of orientation error, and the largest rotation value used.
_ROT_GAIN = 1.5
_ROT_MAX = 0.4
# While the hand is far from its target, turning the wrist is slowed down to this fraction:
# near the edge of the arm's reach, turning the wrist pushes the hand outwards and can cancel
# the movement back towards the object.
_ROT_MIN_FRACTION = 0.2
_ROT_SLOWDOWN_DISTANCE = 0.10

# The arm counts as stuck when, over _STUCK_STEPS steps that each asked for a movement of at
# least _STUCK_ASKED, the hand stayed within _STUCK_RADIUS metres of where it started; it then
# pulls back for _UNSTICK_STEPS steps.
_STUCK_ASKED = 0.2
_STUCK_RADIUS = 0.025
_STUCK_STEPS = 15
_UNSTICK_STEPS = 20
# Height of the Panda's shoulder joint: the mount (0.912 m) plus the first link (0.333 m).
_SHOULDER_Z = 1.245

_OPEN, _CLOSE = -1.0, 1.0

# Distance between the fingertips (sum of the two finger joint positions, in metres).
_WIDTH_EMPTY = 0.008  # below this the gripper has closed on nothing
_WIDTH_OPEN = 0.07  # wide enough to go down around the object

# The hand counts as lined up above the object below the first distance and stops counting
# above the second one (hysteresis).
_ALIGN_ENTER = 0.008
_ALIGN_EXIT = 0.025
_YAW_TOLERANCE = math.radians(10.0)
_GRASP_Z_TOLERANCE = 0.012
# The hand hovers at least this far above its grasp height before going down.
_HOVER_ABOVE_GRASP = 0.05
# Sideways moves start once the hand is within this distance below the height that clears the
# object and the walls: the hand closes in on a target height gradually and would take long to
# reach it exactly.
_CLEAR_Z_SLACK = 0.02
# The hand grips an object this far below its top, so the fingertips stay above the floor, or at
# its centre when that is higher.
_GRASP_BELOW_TOP = 0.03
# The hand never grips lower than this above the surface the object rests on.
_GRASP_ABOVE_SURFACE = 0.015
# The fingers have to stay closed on the object this many steps before the expert lifts.
_GRIP_SETTLE_STEPS = 6
# How far the object may be from the point between the fingertips and still count as held.
_HELD_XY = 0.03
_HELD_Z = 0.04


@dataclass(frozen=True)
class _TaskGeometry:
    """Fixed numbers about one task's scene that `PrivilegedState` does not carry."""

    surface_z: float  # height of the surface the object rests on
    hover_above_object: float  # hand height above the object centre before going down
    safe_z: float  # hand height at which sideways moves cannot hit a wall or the object
    widest_grip: float  # finger width when closed on the object, upper bound
    object_half_height: float  # upright, for the grasp height
    object_radius: float  # lying down (can only), for the grasp height
    yaw_symmetry: float  # the object looks the same after turning by this angle about z
    robot_base_xy: tuple[float, float]  # where the arm is mounted


# Lift: the cube (2.0-2.2 cm half size) rests on a table whose top is at 0.8 m.
# PickPlaceCan: the bins' floors are at 0.82 m and their walls reach 0.90 m; the can is 8.1 cm
# tall with a 2.5 cm radius. Its goal quadrant spans 0.195 x 0.245 m around `goal_pos`.
_GEOMETRY = {
    "Lift": _TaskGeometry(
        surface_z=0.80,
        hover_above_object=0.08,
        safe_z=0.90,
        widest_grip=0.05,
        object_half_height=0.022,
        object_radius=0.022,
        yaw_symmetry=math.pi / 2,
        robot_base_xy=(-0.56, 0.0),
    ),
    "PickPlaceCan": _TaskGeometry(
        surface_z=0.82,
        hover_above_object=0.10,
        safe_z=1.00,
        widest_grip=0.058,
        object_half_height=0.041,
        object_radius=0.025,
        yaw_symmetry=math.pi,
        robot_base_xy=(-0.5, -0.1),
    ),
}

# PickPlaceCan: the hand carries the can at this height, and lets go once the can centre is
# this low above the goal bin floor.
_CARRY_Z = 1.06
_RELEASE_Z = 0.885
# Half extent of the region around `goal_pos` the expert aims to drop the can into. The goal
# quadrant is 0.195 x 0.245 m, so this keeps the can clear of its walls.
_GOAL_HALF_EXTENT = np.array([0.06, 0.08])
# The can counts as in the goal bin up to this far beyond the drop region on each side, which
# still lies inside the goal quadrant.
_IN_GOAL_MARGIN = 0.03
_GOAL_TOP_Z = 0.92
# Lift: hold the cube this far above the goal height so that small sagging still counts.
_LIFT_MARGIN = 0.03
# PickPlaceCan: the open fingers count as clear of the can once they are this much wider than
# the widest grip.
_RELEASED_MARGIN = 0.01


class ScriptedExpert:
    """Moves the hand to finish `task` from any state, using the true simulator state.

    `noise_std` adds Gaussian noise of that standard deviation to the six movement values so
    that recorded attempts differ slightly. `rng` draws that noise; pass a seeded generator for
    repeatable actions.
    """

    def __init__(
        self, task: str, noise_std: float = 0.0, rng: np.random.Generator | None = None
    ) -> None:
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}, expected one of {TASKS}")
        self.task = task
        self.noise_std = noise_std
        self.rng = rng if rng is not None else np.random.default_rng()
        self._geometry = _GEOMETRY[task]
        self.reset()

    def reset(self) -> None:
        """Forget the memory kept between steps. Call when taking over a new attempt."""
        self._closing = False
        self._grip_steps = 0
        self._aligned = False
        self._stuck_anchor: np.ndarray | None = None
        self._still_steps = 0
        self._unstick_steps = 0
        self._was_stuck = False

    def act(self, state: PrivilegedState) -> np.ndarray:
        """Return the next hand movement, shape (7,), every value in [-1, 1]."""
        hand_rot = Rotation.from_quat(state.hand_quat)
        held = self._update_grip(state)

        if held:
            target, speed, gripper = self._carry(state)
            yaw = _yaw_of(hand_rot)  # keep the current heading while holding the object
        elif self.task == "PickPlaceCan" and _in_goal_bin(state):
            target, speed, gripper = self._retreat(state)
            yaw = _yaw_of(hand_rot)
        else:
            yaw = self._grasp_yaw(state)
            target, speed, gripper = self._approach(state, hand_rot, yaw)

        error = target - state.hand_pos
        distance = float(np.linalg.norm(error))
        turn_limit = _ROT_MAX * max(_ROT_MIN_FRACTION, 1.0 - distance / _ROT_SLOWDOWN_DISTANCE)
        action = np.zeros(ACTION_DIM)
        action[:3] = _capped(_POS_GAIN * error, speed)
        turn = _rotation_error(hand_rot, yaw)
        if self._was_stuck:
            turn = np.array([0.0, 0.0, _wrap(yaw - _yaw_of(hand_rot))])
        action[3:6] = _capped(_ROT_GAIN * turn, turn_limit)
        if self._is_stuck(state, action[:3]):
            self._unstick_steps = _UNSTICK_STEPS
            self._was_stuck = True
        if self._unstick_steps > 0:
            self._unstick_steps -= 1
            action[:6] = self._unstick_movement(state)
        if self.noise_std > 0.0:
            action[:6] += self.rng.normal(0.0, self.noise_std, size=6)
        action[6] = gripper
        return np.clip(action, -1.0, 1.0)

    def _is_stuck(self, state: PrivilegedState, movement: np.ndarray) -> bool:
        """Whether the hand has hardly moved for a while although it was asked to move."""
        asked = float(np.linalg.norm(movement)) >= _STUCK_ASKED and self._unstick_steps == 0
        if (
            not asked
            or self._stuck_anchor is None
            or np.linalg.norm(state.hand_pos - self._stuck_anchor) > _STUCK_RADIUS
        ):
            self._stuck_anchor = state.hand_pos.copy()
            self._still_steps = 0
            return False
        self._still_steps += 1
        if self._still_steps >= _STUCK_STEPS:
            self._stuck_anchor = None
            return True
        return False

    def _unstick_movement(self, state: PrivilegedState) -> np.ndarray:
        """Pull the hand straight towards the shoulder, without turning the wrist."""
        shoulder = np.array([*self._geometry.robot_base_xy, _SHOULDER_Z])
        toward_shoulder = np.zeros(6)
        toward_shoulder[:3] = shoulder - state.hand_pos
        toward_shoulder[:3] /= max(float(np.linalg.norm(toward_shoulder[:3])), 1e-6)
        return toward_shoulder

    def _update_grip(self, state: PrivilegedState) -> bool:
        """Track the closing gripper and return whether the object is firmly held."""
        width = _finger_width(state)
        between = self._object_between_fingers(state)
        closed_on_object = between and _WIDTH_EMPTY < width < self._geometry.widest_grip
        placed = self.task == "PickPlaceCan" and _in_goal_bin(state)
        if not self._closing and closed_on_object and not placed:
            # Handed over with the object already in a closed hand: keep holding it.
            self._closing = True
            self._grip_steps = _GRIP_SETTLE_STEPS
        if self._closing:
            if between and width > _WIDTH_EMPTY:
                self._grip_steps += 1
            else:  # closed on nothing, or the object slipped out
                self._closing = False
                self._grip_steps = 0
        return self._closing and self._grip_steps >= _GRIP_SETTLE_STEPS

    def _object_between_fingers(self, state: PrivilegedState) -> bool:
        offset = state.object_pos - state.hand_pos
        return bool(np.linalg.norm(offset[:2]) < _HELD_XY and abs(offset[2]) < _HELD_Z)

    def _approach(
        self, state: PrivilegedState, hand_rot: Rotation, yaw: float
    ) -> tuple[np.ndarray, float, float]:
        """Line up above the object with the gripper open, go down, then close."""
        geometry = self._geometry
        if self._closing:  # fingers closing on the object: hold still until the grip settles
            return state.hand_pos.copy(), _SLOW, _CLOSE

        xy_error = float(np.linalg.norm(state.object_pos[:2] - state.hand_pos[:2]))
        if self._aligned and xy_error > _ALIGN_EXIT:
            self._aligned = False
        elif not self._aligned and xy_error < _ALIGN_ENTER:
            self._aligned = True

        grasp_z = self._grasp_height(state)
        hover_z = max(
            state.object_pos[2] + geometry.hover_above_object, grasp_z + _HOVER_ABOVE_GRASP
        )
        target = np.array([state.object_pos[0], state.object_pos[1], hover_z])

        if not self._aligned:
            # Sideways moves happen only once the hand is high enough to pass over the object
            # and any wall; below that, go straight up first.
            clear_z = min(hover_z, geometry.safe_z) - _CLEAR_Z_SLACK
            if state.hand_pos[2] < clear_z and xy_error > _ALIGN_EXIT:
                target[:2] = state.hand_pos[:2]
                target[2] = max(hover_z, state.hand_pos[2])
            return target, _FAST, _OPEN

        ready_to_descend = (
            _finger_width(state) > _WIDTH_OPEN
            and abs(_wrap(_yaw_of(hand_rot) - yaw)) < _YAW_TOLERANCE
        )
        if not ready_to_descend:
            return target, _SLOW, _OPEN
        target[2] = grasp_z
        if abs(state.hand_pos[2] - grasp_z) < _GRASP_Z_TOLERANCE:
            self._closing = True
            self._grip_steps = 0
            return target, _SLOW, _CLOSE
        return target, _SLOW, _OPEN

    def _carry(self, state: PrivilegedState) -> tuple[np.ndarray, float, float]:
        """Move the held object to the goal; let go once it is low in the goal bin."""
        if self.task == "Lift":
            rise = state.goal_pos[2] + _LIFT_MARGIN - state.object_pos[2]
            target = state.hand_pos + np.array([0.0, 0.0, max(rise, 0.0)])
            return target, _FAST, _CLOSE

        # The hand moves so that the object, not the hand, ends up over the goal.
        grip_offset = state.object_pos[:2] - state.hand_pos[:2]
        goal_xy = state.goal_pos[:2] - grip_offset
        above_goal = np.all(np.abs(state.object_pos[:2] - state.goal_pos[:2]) < _GOAL_HALF_EXTENT)
        if not above_goal:
            target = np.array([goal_xy[0], goal_xy[1], _CARRY_Z])
            if state.hand_pos[2] < self._geometry.safe_z:
                target[:2] = state.hand_pos[:2]  # lift clear of the bin walls first
            return target, _FAST, _CLOSE

        drop = state.object_pos[2] - _RELEASE_Z
        if drop <= 0.0:
            self._closing = False
            self._grip_steps = 0
            return state.hand_pos.copy(), _SLOW, _OPEN
        target = np.array([goal_xy[0], goal_xy[1], state.hand_pos[2] - drop])
        return target, _FAST, _CLOSE

    def _retreat(self, state: PrivilegedState) -> tuple[np.ndarray, float, float]:
        """The can is in the goal bin: open the hand, then move straight up, away from it."""
        target = state.hand_pos.copy()
        if _finger_width(state) > self._geometry.widest_grip + _RELEASED_MARGIN:
            target[2] = self._geometry.safe_z  # rising earlier would drag the can along
        return target, _SLOW, _OPEN

    def _grasp_height(self, state: PrivilegedState) -> float:
        """Hand height for closing the fingers: near the object centre, above the surface."""
        geometry = self._geometry
        if _is_lying(state):
            reach = geometry.object_radius
        else:
            reach = geometry.object_half_height
        offset = max(0.0, reach - _GRASP_BELOW_TOP)
        return max(state.object_pos[2] + offset, geometry.surface_z + _GRASP_ABOVE_SURFACE)

    def _grasp_yaw(self, state: PrivilegedState) -> float:
        """Hand yaw for the grasp: fingers closing across the object's narrow side."""
        if self.task == "PickPlaceCan":
            if not _is_lying(state):
                return 0.0  # an upright can is round from above
            # Hand x axis along the can's axis, so the fingers close across its width.
            axis = Rotation.from_quat(state.object_quat).as_matrix()[:, 2]
            object_yaw = math.atan2(axis[1], axis[0])
        else:
            x_axis = Rotation.from_quat(state.object_quat).as_matrix()[:, 0]
            object_yaw = math.atan2(x_axis[1], x_axis[0])
        # Of the yaws that look the same, pick the one closest to the neutral wrist.
        step = self._geometry.yaw_symmetry
        return object_yaw - step * round(object_yaw / step)


def _finger_width(state: PrivilegedState) -> float:
    return float(state.finger_qpos[0] - state.finger_qpos[1])


def _is_lying(state: PrivilegedState) -> bool:
    """Whether the object's own z axis points more sideways than up."""
    up = Rotation.from_quat(state.object_quat).as_matrix()[2, 2]
    return abs(up) < 0.5


def _in_goal_bin(state: PrivilegedState) -> bool:
    """PickPlaceCan: the can is inside the goal quadrant, low enough to rest in it."""
    inside = np.all(
        np.abs(state.object_pos[:2] - state.goal_pos[:2]) < _GOAL_HALF_EXTENT + _IN_GOAL_MARGIN
    )
    return bool(inside and state.object_pos[2] < _GOAL_TOP_Z)


def _yaw_of(rot: Rotation) -> float:
    """Heading of the hand's x axis in the horizontal plane."""
    x_axis = rot.as_matrix()[:, 0]
    return math.atan2(x_axis[1], x_axis[0])


def _rotation_error(rot: Rotation, yaw: float) -> np.ndarray:
    """Axis-angle turn, in world axes, from `rot` to pointing straight down at `yaw`."""
    target = Rotation.from_euler("z", yaw) * Rotation.from_euler("x", math.pi)
    return (target * rot.inv()).as_rotvec()


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _capped(vector: np.ndarray, limit: float) -> np.ndarray:
    """Scale `vector` down so its length is at most `limit`, keeping its direction."""
    norm = float(np.linalg.norm(vector))
    return vector if norm <= limit else vector * (limit / norm)
