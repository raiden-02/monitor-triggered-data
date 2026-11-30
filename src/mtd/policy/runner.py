"""Running a trained policy in one or many environments.

Receding-horizon control as in Diffusion Policy (Chi et al., 2023): from the last two
observations, sample a 16-step plan, execute its first 8 steps, then sample a new plan from the
observations at that moment. Each environment has its own random generator, seeded at reset, that
draws the starting noise of every plan. DDIM with eta = 0 adds no other randomness, so an attempt
replays identically from the same seed and the same observations.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from mtd.contract import ACTION_DIM, Obs
from mtd.policy.scheduler import NoiseScheduler
from mtd.policy.train import build_policy, load_checkpoint


def _exact_convolutions() -> contextlib.AbstractContextManager:
    """Deterministic float32 convolutions without TF32 rounding.

    TF32 rounding errors depend on the batch size, and the sampler amplifies them; without it a
    plan barely depends on how many environments share the batch.
    """
    return torch.backends.cudnn.flags(
        enabled=True, benchmark=False, deterministic=True, allow_tf32=False
    )


class BatchedPolicyRunner:
    """Drives `num_envs` environments at once with one network.

    Environments may finish attempts at different times: `reset` takes the environments to reset,
    and each environment replans on its own 8-step rhythm. Only the environments that need a new
    plan at a step are sent through the network.
    """

    def __init__(
        self,
        checkpoint: Path | str,
        num_envs: int,
        device: str = "cuda",
        weights: str = "ema",
        num_inference_steps: int | None = None,
    ):
        stored = load_checkpoint(checkpoint, device)
        self.policy_version: str = stored["policy_version"]
        self.policy = build_policy(stored, weights).to(device).eval()
        self.config = self.policy.config
        self.scheduler = NoiseScheduler(self.config.num_train_steps)
        self.num_inference_steps = num_inference_steps or self.config.num_inference_steps
        self.num_envs = num_envs
        self.device = device
        self._images: torch.Tensor | None = None  # (N, n_obs, cameras, H, W, 3) uint8
        self._proprio: torch.Tensor | None = None  # (N, n_obs, PROPRIO_DIM)
        self._started = np.zeros(num_envs, dtype=bool)
        self._plan = np.zeros((num_envs, self.config.n_action_steps, ACTION_DIM), np.float32)
        self._plan_step = np.full(num_envs, self.config.n_action_steps)
        self._generators = [torch.Generator() for _ in range(num_envs)]
        self.replans = np.zeros(num_envs, dtype=np.int64)  # plans sampled since reset

    def reset(self, seeds: Sequence[int], env_ids: Sequence[int] | None = None) -> None:
        """Start new attempts in `env_ids` (all by default), seeding each one's sampling."""
        env_ids = range(self.num_envs) if env_ids is None else env_ids
        if len(seeds) != len(env_ids):
            raise ValueError("one seed per environment")
        for env, seed in zip(env_ids, seeds, strict=True):
            self._generators[env].manual_seed(int(seed))
            self._started[env] = False
            self._plan_step[env] = self.config.n_action_steps
            self.replans[env] = 0

    @torch.no_grad()
    def act(self, images: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        """Next hand movement for every environment.

        images (N, cameras, H, W, 3) uint8, proprio (N, PROPRIO_DIM) -> actions (N, ACTION_DIM).
        """
        self._images, self._proprio = self._history_with(images, proprio)
        self._started[:] = True
        stale = np.flatnonzero(self._plan_step >= self.config.n_action_steps)
        if stale.size:
            with _exact_convolutions():
                self._plan[stale] = self._sample(stale)
            self._plan_step[stale] = 0
            self.replans[stale] += 1
        actions = self._plan[np.arange(self.num_envs), self._plan_step].copy()
        self._plan_step += 1
        return actions

    @torch.no_grad()
    def embed(self, images: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        """Conditioning vectors (N, cond_dim) for the history that ends with these observations.

        Call it before `act` with the same observations; it does not change the history.
        """
        history_images, history_proprio = self._history_with(images, proprio)
        with _exact_convolutions():
            return self.policy.condition(history_images, history_proprio).cpu().numpy()

    def _history_with(
        self, images: np.ndarray, proprio: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The observation history after appending one step; a fresh attempt repeats the step,
        the same padding the training windows use."""
        new_images = torch.as_tensor(images, device=self.device).unsqueeze(1)
        new_proprio = torch.as_tensor(proprio, device=self.device, dtype=torch.float32).unsqueeze(1)
        n_obs = self.config.n_obs_steps
        padded_images = new_images.expand(-1, n_obs, *new_images.shape[2:])
        padded_proprio = new_proprio.expand(-1, n_obs, -1)
        if self._images is None:
            return padded_images.clone(), padded_proprio.clone()
        started = torch.as_tensor(self._started, device=self.device).view(-1, 1, 1)
        shifted_images = torch.cat([self._images[:, 1:], new_images], dim=1)
        shifted_proprio = torch.cat([self._proprio[:, 1:], new_proprio], dim=1)
        return (
            torch.where(started.view(-1, 1, 1, 1, 1, 1), shifted_images, padded_images),
            torch.where(started, shifted_proprio, padded_proprio),
        )

    def _sample(self, envs: np.ndarray) -> np.ndarray:
        """New plans for `envs`: the first `n_action_steps` of a sampled `horizon`-step sequence."""
        index = torch.as_tensor(envs, device=self.device)
        cond = self.policy.condition(self._images[index], self._proprio[index])
        shape = (self.config.horizon, ACTION_DIM)
        noise = torch.stack([torch.randn(shape, generator=self._generators[e]) for e in envs])
        actions = self.scheduler.sample(
            lambda x, t: self.policy.predict_noise(x, t, cond),
            noise.to(self.device),
            self.num_inference_steps,
        )
        actions = self.policy.normalizer.unnormalize("action", actions)
        return actions[:, : self.config.n_action_steps].cpu().numpy()


class PolicyRunner:
    """Drives one environment; the same computation as `BatchedPolicyRunner` with one env."""

    def __init__(self, checkpoint: Path | str, device: str = "cuda", **kwargs: object):
        self._batched = BatchedPolicyRunner(checkpoint, 1, device, **kwargs)
        self.policy_version = self._batched.policy_version
        self.config = self._batched.config

    @property
    def replans(self) -> int:
        """Plans sampled since the last reset."""
        return int(self._batched.replans[0])

    def reset(self, seed: int = 0) -> None:
        """Start a new attempt; `seed` fixes the noise of every plan in it."""
        self._batched.reset([seed])

    def act(self, obs: Obs) -> np.ndarray:
        """Next hand movement (ACTION_DIM,) for this observation."""
        return self._batched.act(obs.images[None], obs.proprio[None])[0]

    def embed(self, obs: Obs) -> np.ndarray:
        """Conditioning vector (cond_dim,) for the history ending with `obs`; call before `act`."""
        return self._batched.embed(obs.images[None], obs.proprio[None])[0]
