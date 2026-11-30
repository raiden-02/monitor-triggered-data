"""One attempt in the simulator: the loop that every stage of the study runs.

Who chooses each hand movement:

- With no policy, the scripted expert drives from step 0 (base data, "whole attempts").
- With a policy, the policy drives. Before every policy step a takeover rule, if given, is asked
  whether the expert takes over now; from that step on the expert drives to the end.

If a monitor is given, the policy's feature vector for each policy step is scored before the
policy acts, and the takeover rule sees that score (NaN without a monitor). Steps the expert
drives after a takeover are not scored.

An attempt ends at success or after `env.horizon` steps. Step t records the observation the
movement was chosen from and the movement actually applied (clipped to [-1, 1]).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

from mtd.contract import Obs, PrivilegedState
from mtd.dataset import ACTOR_EXPERT, ACTOR_POLICY, Attempt, AttemptInfo
from mtd.expert import ScriptedExpert
from mtd.looks import Look

if TYPE_CHECKING:
    from mtd.monitor import RNDMonitor
    from mtd.policy.runner import BatchedPolicyRunner

# Separates the expert's noise from every other random stream seeded with the attempt's seed.
_EXPERT_NOISE_STREAM = 0xE4E7

# Asked before every policy step: (step, monitor score or NaN) -> does the expert take over now?
TakeoverRule = Callable[[int, float], bool]


class Env(Protocol):
    """What the attempt loop needs from `mtd.env.ArmEnv`."""

    task: str
    horizon: int

    def reset(self, seed: int, look: Look | None = None) -> Obs: ...
    def step(self, action: np.ndarray) -> tuple[Obs, bool]: ...
    def privileged_state(self) -> PrivilegedState: ...


class Policy(Protocol):
    """What the attempt loop needs from `mtd.policy.runner.PolicyRunner`."""

    policy_version: str

    def reset(self, seed: int = 0) -> None: ...
    def embed(self, obs: Obs) -> np.ndarray: ...
    def act(self, obs: Obs) -> np.ndarray: ...


def make_expert(task: str, seed: int, noise_std: float) -> ScriptedExpert:
    """The expert for one attempt, its noise seeded from the attempt's seed."""
    rng = np.random.default_rng([seed, _EXPERT_NOISE_STREAM])
    return ScriptedExpert(task, noise_std=noise_std, rng=rng)


def run_attempt(
    env: Env,
    seed: int,
    look: Look,
    *,
    method: str,
    expert_noise_std: float,
    policy: Policy | None = None,
    takeover: TakeoverRule | None = None,
    monitor: RNDMonitor | None = None,
) -> Attempt:
    """Run one attempt from `env.reset(seed, look)` and return it ready for `DatasetWriter`.

    method: the collection method stored with the attempt (`mtd.dataset.METHODS`).
    expert_noise_std: noise on the expert's movements, whenever the expert drives.
    policy: drives from step 0 if given; otherwise the expert drives the whole attempt.
    takeover: asked before every policy step; needs a policy.
    monitor: scores every policy step; needs a policy.
    """
    if policy is None and (takeover is not None or monitor is not None):
        raise ValueError("a takeover rule or a monitor needs a policy")

    obs = env.reset(seed, look)
    expert = make_expert(env.task, seed, expert_noise_std)
    if policy is not None:
        policy.reset(seed)
    takeover_step = 0 if policy is None else -1

    images, proprio, actions, actor, scores = [], [], [], [], []
    success = False
    for step in range(env.horizon):
        score = float("nan")
        if takeover_step < 0:
            if monitor is not None:
                # embed reads the history up to this step; act then appends this step to it.
                score = float(monitor.score(policy.embed(obs)[None])[0])
            if takeover is not None and takeover(step, score):
                takeover_step = step
        if takeover_step >= 0:
            action, who = expert.act(env.privileged_state()), ACTOR_EXPERT
        else:
            action, who = policy.act(obs), ACTOR_POLICY
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        images.append(obs.images)
        proprio.append(obs.proprio)
        actions.append(action)
        actor.append(who)
        scores.append(score)
        obs, success = env.step(action)
        if success:
            break

    threshold = monitor.threshold if monitor is not None else None
    info = AttemptInfo(
        seed=seed,
        look=look.to_dict(),
        method=method,
        policy_version=policy.policy_version if policy is not None else "",
        monitor_version=monitor.version if monitor is not None else "",
        threshold=float("nan") if threshold is None else threshold,
        takeover_step=takeover_step,
        success=success,
        task=env.task,
    )
    return Attempt(
        info=info,
        images=np.stack(images),
        proprio=np.stack(proprio).astype(np.float32),
        actions=np.stack(actions),
        actor=np.array(actor, dtype=np.uint8),
        monitor_score=np.array(scores, dtype=np.float32),
    )


def recorded_features(
    runner: BatchedPolicyRunner, images: np.ndarray, proprio: np.ndarray, batch_size: int = 256
) -> np.ndarray:
    """The policy's feature vectors for every step of one recorded attempt, shape (T, cond_dim).

    Row t equals what `PolicyRunner.embed` returns at step t of the attempt when it is run live:
    the history of the last `n_obs_steps` observations, with step 0 standing in for the steps
    before it. Computed in batches, so it is far faster than replaying the attempt.
    """
    n_obs = runner.config.n_obs_steps
    steps = len(images)
    history = np.maximum(np.arange(steps)[:, None] + np.arange(1 - n_obs, 1)[None], 0)
    features = []
    # The runner's settings: exact float32 convolutions, so features do not depend on batch size.
    with (
        torch.no_grad(),
        torch.backends.cudnn.flags(
            enabled=True, benchmark=False, deterministic=True, allow_tf32=False
        ),
    ):
        for start in range(0, steps, batch_size):
            index = history[start : start + batch_size]
            batch_images = torch.as_tensor(images[index], device=runner.device)
            batch_proprio = torch.as_tensor(proprio[index], device=runner.device)
            features.append(runner.policy.condition(batch_images, batch_proprio).cpu().numpy())
    return np.concatenate(features)
