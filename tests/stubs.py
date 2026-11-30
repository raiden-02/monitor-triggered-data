"""Light stand-ins for the simulator, the policy and the monitor, for fast tests of the loops.

Every observation carries its step and seed in the proprio vector (proprio[0] = step,
proprio[1] = seed), so a test can tell which observation a call saw.
"""

from __future__ import annotations

import numpy as np
import torch

from mtd.contract import ACTION_DIM, CAMERAS, IMAGE_SIZE, PROPRIO_DIM, Obs, PrivilegedState
from mtd.dataset import NormStats
from mtd.looks import Look
from mtd.policy.model import DiffusionPolicy, PolicyConfig
from mtd.policy.train import EMA, TrainConfig, save_checkpoint

FEATURE_DIM = 4


class StubEnv:
    """Finishes the task after `seed % 7 + done_after` steps, or never if `done_after` is None."""

    def __init__(self, task: str = "PickPlaceCan", horizon: int = 30, done_after: int | None = 10):
        self.task = task
        self.horizon = horizon
        self.done_after = done_after
        self._seed = 0
        self._step = 0

    def reset(self, seed: int, look: Look | None = None) -> Obs:
        self._seed, self._step = seed, 0
        return self._obs()

    def step(self, action: np.ndarray) -> tuple[Obs, bool]:
        assert action.shape == (ACTION_DIM,)
        self._step += 1
        done = self.done_after is not None and self._step >= self._seed % 7 + self.done_after
        return self._obs(), done

    def privileged_state(self) -> PrivilegedState:
        # Hand straight above an upright object, gripper open: the expert moves down to it.
        return PrivilegedState(
            object_pos=np.array([0.0, 0.0, 0.86]),
            object_quat=np.array([0.0, 0.0, 0.0, 1.0]),
            hand_pos=np.array([0.0, 0.0, 1.0]),
            hand_quat=np.array([1.0, 0.0, 0.0, 0.0]),
            finger_qpos=np.array([0.04, -0.04]),
            goal_pos=np.array([0.1, 0.3, 0.85]),
        )

    def close(self) -> None:
        pass

    def _obs(self) -> Obs:
        images = np.full((len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3), self._step % 256, np.uint8)
        proprio = np.zeros(PROPRIO_DIM, np.float32)
        proprio[:2] = self._step, self._seed
        return Obs(images=images, proprio=proprio)


class StubPolicy:
    """Logs every call with the step it saw. Its actions depend on the seed and the step."""

    policy_version = "stub-policy"

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def reset(self, seed: int = 0) -> None:
        self.calls.append(("reset", seed))

    def embed(self, obs: Obs) -> np.ndarray:
        self.calls.append(("embed", int(obs.proprio[0])))
        return np.array([obs.proprio[0], obs.proprio[1], 0.0, 1.0], np.float32)

    def act(self, obs: Obs) -> np.ndarray:
        self.calls.append(("act", int(obs.proprio[0])))
        step, seed = obs.proprio[:2]
        return np.sin(np.arange(ACTION_DIM) + 0.1 * step + seed).astype(np.float32)


class StubMonitor:
    """Scores a step by its step number, so a step's score is easy to predict."""

    version = "stub-monitor"

    def __init__(self, threshold: float | None = 5.5) -> None:
        self.threshold = threshold

    def score(self, features: np.ndarray) -> np.ndarray:
        assert features.shape == (1, FEATURE_DIM)
        return features[:, 0].astype(np.float64)


def untrained_checkpoint(path) -> None:
    """A small policy with fixed random weights, saved as a checkpoint the runners can load."""
    config = PolicyConfig(down_dims=(32, 64, 128), step_embed_dim=32)
    ones = {"action": np.ones(ACTION_DIM, np.float32), "proprio": np.ones(PROPRIO_DIM, np.float32)}
    stats = NormStats(-ones["action"], ones["action"], -ones["proprio"], ones["proprio"])
    torch.manual_seed(0)
    model = DiffusionPolicy(config, stats)
    save_checkpoint(
        path, model, EMA(model, 0.75, 0.9999), stats, TrainConfig(policy=config), [], ""
    )
