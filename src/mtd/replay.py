"""Replaying a recorded attempt in the simulator, checked step by step against the recording.

The physics is deterministic: from the same seed and look, the same hand movements give the same
hand numbers (proprio) bit for bit. A replay applies an attempt's recorded movements one by one
and requires, at every step, hand numbers exactly equal to the recorded ones, and an outcome and
length equal to the recorded ones. Views rendered during a replay that passes these checks
therefore show exactly the recorded attempt.

Pictures are compared too, but within `PICTURE_TOLERANCE`: the renderer's rasterisation on a GPU
is not bit-repeatable, so a replayed picture can differ from the recorded one by one grey level
in a few channel values even though the scene is the same. Larger differences raise.

States: state t is the scene before movement t, and state T (the attempt's length) is the scene
after the last movement. Recorded observations exist for states 0 to T - 1.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from mtd.contract import Obs
from mtd.dataset import DatasetReader
from mtd.looks import Look

# Largest absolute difference allowed between a replayed and a recorded picture channel value.
PICTURE_TOLERANCE = 1


class ViewEnv(Protocol):
    """What a replay needs from `mtd.env.ArmEnv`."""

    horizon: int

    def reset(self, seed: int, look: Look | None = None) -> Obs: ...
    def step(self, action: np.ndarray) -> tuple[Obs, bool]: ...
    def render_view(self, size: int) -> np.ndarray: ...


class ReplayMismatch(ValueError):
    """The replay is not the recorded attempt."""


@dataclass(frozen=True)
class Recording:
    """What a replay reproduces from one recorded attempt."""

    seed: int
    look: Look
    actions: np.ndarray  # (T, ACTION_DIM) the movements applied
    images: np.ndarray  # (T, cameras, H, W, 3) uint8, the pictures they were chosen from
    proprio: np.ndarray  # (T, PROPRIO_DIM) float32, the hand numbers they were chosen from
    success: bool

    @classmethod
    def read(cls, reader: DatasetReader, name: str) -> Recording:
        """One attempt of a dataset file. Raises ValueError for an attempt cut short by the
        budget: its last movements are missing, so it cannot be replayed to its end."""
        info = reader.info(name)
        if info.cut:
            raise ValueError(f"attempt {name} was cut short and cannot be replayed")
        return cls(
            seed=info.seed,
            look=Look.from_dict(info.look),
            actions=reader.array(name, "actions"),
            images=reader.array(name, "images"),
            proprio=reader.array(name, "proprio"),
            success=info.success,
        )


@dataclass(frozen=True)
class Replay:
    """Views rendered during a replay that matched its recording."""

    views: dict[int, np.ndarray]  # per requested state: (size, size, 3) uint8
    end_pictures: np.ndarray  # the observation pictures of state T, which has no recording
    largest_difference: int  # largest absolute picture difference from the recording
    differing_values: int  # picture channel values that differ from the recording at all


def picture_differences(replayed: np.ndarray, recorded: np.ndarray) -> np.ndarray:
    """Absolute differences between two uint8 pictures of the same shape."""
    if replayed.shape != recorded.shape:
        raise ReplayMismatch(f"picture shape {replayed.shape} != recorded {recorded.shape}")
    return np.abs(replayed.astype(np.int16) - recorded.astype(np.int16))


def replay(
    env: ViewEnv, recording: Recording, view_size: int, view_states: Collection[int]
) -> Replay:
    """Apply the recorded movements from `env.reset(seed, look)`, rendering a view of every
    state in `view_states` (0 to T).

    Raises ReplayMismatch if the hand numbers differ from the recorded ones at any step, if a
    picture differs by more than `PICTURE_TOLERANCE`, if the task finishes before the last
    movement, or if the outcome differs (a failed attempt must also have run to the horizon).
    """
    length = len(recording.actions)
    obs = env.reset(recording.seed, recording.look)
    views: dict[int, np.ndarray] = {}
    largest = differing = 0
    done = False
    for step in range(length):
        if not np.array_equal(obs.proprio, recording.proprio[step]):
            raise ReplayMismatch(f"hand numbers differ from the recording at step {step}")
        differences = picture_differences(obs.images, recording.images[step])
        step_largest = int(differences.max())
        if step_largest > PICTURE_TOLERANCE:
            raise ReplayMismatch(
                f"pictures differ from the recording by {step_largest} at step {step}"
            )
        largest = max(largest, step_largest)
        differing += int(np.count_nonzero(differences))
        if step in view_states:
            views[step] = env.render_view(view_size)
        obs, done = env.step(recording.actions[step])
        if done and step < length - 1:
            raise ReplayMismatch(f"the replay finished at step {step} of {length}")
    if done != recording.success:
        raise ReplayMismatch(f"the replay {'passed' if done else 'failed'}, the recording did not")
    if not done and length != env.horizon:
        raise ReplayMismatch(f"a failed attempt of {length} steps stops before the horizon")
    if length in view_states:
        views[length] = env.render_view(view_size)
    return Replay(
        views=views,
        end_pictures=obs.images,
        largest_difference=largest,
        differing_values=differing,
    )
