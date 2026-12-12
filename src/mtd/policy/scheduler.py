"""Noise schedule for training (DDPM) and fast deterministic sampling (DDIM).

Training (Ho et al., 2020) mixes a clean action sequence x0 with Gaussian noise eps:

    x_t = sqrt(abar_t) * x0 + sqrt(1 - abar_t) * eps,   t in 0 .. num_train_steps - 1

and the network learns to predict eps from x_t. `abar_t` falls from about 1 to about 0 along the
squared-cosine schedule (Nichol & Dhariwal, 2021), the schedule Diffusion Policy uses.

Sampling (Song et al., 2021, DDIM with eta = 0) visits only `num_inference_steps` of those noise
levels. At each visited level it estimates x0 from the predicted noise and moves to the next
lower level along the same noise direction. With eta = 0 no new noise is added, so the result is
fully determined by the starting noise, which makes sampling repeatable from a seed.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch


def squared_cosine_alpha_bars(num_steps: int, max_beta: float = 0.999) -> torch.Tensor:
    """abar_t for t = 0 .. num_steps - 1 (Nichol & Dhariwal, 2021, eq. 17).

    Each step's beta is capped at `max_beta` so the last steps do not destroy the signal at once.
    """

    def f(t: float) -> float:
        return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

    betas = torch.tensor(
        [min(1 - f((i + 1) / num_steps) / f(i / num_steps), max_beta) for i in range(num_steps)],
        dtype=torch.float64,
    )
    return torch.cumprod(1 - betas, dim=0)


class NoiseScheduler:
    """DDPM noise schedule with epsilon prediction and DDIM sampling."""

    def __init__(self, num_train_steps: int = 100, clip_sample: float | None = 1.0):
        self.num_train_steps = num_train_steps
        # Actions are normalised to [-1, 1], so estimates of x0 are clipped to that range,
        # as in Diffusion Policy's configuration. None leaves them unclipped.
        self.clip_sample = clip_sample
        self.alpha_bars = squared_cosine_alpha_bars(num_train_steps).float()

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Noisy sample x_t for a batch of clean samples and per-sample steps `t` (B,)."""
        abar = self.alpha_bars.to(x0.device)[t].view(-1, *([1] * (x0.dim() - 1)))
        return abar.sqrt() * x0 + (1 - abar).sqrt() * noise

    def inference_timesteps(self, num_inference_steps: int) -> list[int]:
        """Noise levels visited by DDIM, from the noisiest down.

        Starts at the last training step and steps down by num_train_steps / num_inference_steps
        (rounded), e.g. 99, 89, ..., 9 for 100 and 10 ("trailing" spacing, Lin et al., 2024), so
        sampling starts from the noise level the network saw as the noisiest in training.
        """
        ratio = self.num_train_steps / num_inference_steps
        return [round(self.num_train_steps - i * ratio) - 1 for i in range(num_inference_steps)]

    @torch.no_grad()
    def sample(
        self,
        predict_noise: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        noise: torch.Tensor,
        num_inference_steps: int = 10,
    ) -> torch.Tensor:
        """Run DDIM (eta = 0) from `noise`; `predict_noise(x_t, t)` gets t as a (B,) tensor."""
        alpha_bars = self.alpha_bars.to(noise.device)
        steps = self.inference_timesteps(num_inference_steps)
        x = noise
        for i, t in enumerate(steps):
            t_batch = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
            eps = predict_noise(x, t_batch).to(x.dtype)
            abar = alpha_bars[t]
            # The final step goes to the clean sample, whose abar is 1.
            abar_prev = alpha_bars[steps[i + 1]] if i + 1 < len(steps) else alpha_bars.new_ones(())
            x0 = (x - (1 - abar).sqrt() * eps) / abar.sqrt()
            if self.clip_sample is not None:
                x0 = x0.clamp(-self.clip_sample, self.clip_sample)
                # Recompute the noise direction so it agrees with the clipped estimate.
                eps = (x - abar.sqrt() * x0) / (1 - abar).sqrt()
            x = abar_prev.sqrt() * x0 + (1 - abar_prev).sqrt() * eps
        return x
