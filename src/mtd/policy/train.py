"""Training by imitation: the network learns to predict the noise added to expert action windows.

One update (Chi et al., 2023):
  1. take a batch of training windows (2 observation steps, 16 expert actions),
  2. pick a random diffusion step t per sample and noise the normalised actions to that level,
  3. predict that noise from the noisy actions, t and the observation, and minimise the squared
     error.

The same function either starts from scratch or continues a checkpoint for a fixed number of
updates, which is how the study gives every collection method the same training effort.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mtd.dataset import NormStats, TrainingWindows, compute_norm_stats
from mtd.policy.model import DiffusionPolicy, PolicyConfig
from mtd.policy.scheduler import NoiseScheduler

CHECKPOINT_FORMAT = 1


@dataclass(frozen=True)
class TrainConfig:
    """Optimiser and schedule settings (defaults follow Chi et al., 2023)."""

    batch_size: int = 64
    lr: float = 1e-4
    betas: tuple[float, float] = (0.95, 0.999)
    weight_decay: float = 1e-6
    warmup_updates: int = 500
    ema_power: float = 0.75
    ema_max_decay: float = 0.9999
    mixed_precision: bool = True
    seed: int = 0
    log_every: int = 100
    policy: PolicyConfig = field(default_factory=PolicyConfig)


class EMA:
    """Exponential moving average of a model's weights, used for running the policy.

    The decay grows with the number of updates, 1 - (1 + n)^-power, capped at `max_decay`
    (the warm-up form used by Diffusion Policy), so early weights are forgotten quickly.
    """

    def __init__(self, model: nn.Module, power: float, max_decay: float, updates: int = 0):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.power = power
        self.max_decay = max_decay
        self.updates = updates

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Move the average one step towards `model`'s current weights."""
        self.updates += 1
        decay = min(self.max_decay, max(0.0, 1 - (1 + self.updates) ** -self.power))
        averaged = list(self.model.parameters())
        current = list(model.parameters())
        # Private, but the one call that updates every parameter at once instead of in a Python
        # loop; torch's own optimisers use the same `_foreach` functions.
        torch._foreach_lerp_(averaged, current, 1 - decay)
        for avg_buffer, buffer in zip(self.model.buffers(), model.buffers(), strict=True):
            avg_buffer.copy_(buffer)


def read_loss_log(run_dir: Path | str) -> list[dict[str, float]]:
    """The records of a training run's `loss.jsonl`, in order."""
    with open(Path(run_dir) / "loss.jsonl", encoding="utf-8") as log:
        return [json.loads(line) for line in log]


def lr_factor(update: int, warmup: int, total: int) -> float:
    """Linear warm-up for `warmup` updates, then cosine decay to zero at `total`."""
    if update < warmup:
        return (update + 1) / warmup
    progress = (update - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def policy_version(state_dict: dict[str, torch.Tensor]) -> str:
    """Short content hash of a set of weights: equal weights give equal versions."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        digest.update(name.encode())
        digest.update(
            state_dict[name].detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        )
    return digest.hexdigest()[:16]


def save_checkpoint(
    path: Path,
    model: DiffusionPolicy,
    ema: EMA,
    stats: NormStats,
    train_config: TrainConfig,
    dataset_versions: Sequence[str],
    parent_version: str,
) -> str:
    """Write a checkpoint and return its policy version (the hash of the EMA weights)."""
    ema_state = ema.model.state_dict()
    version = policy_version(ema_state)
    config = asdict(train_config)
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "policy_version": version,
            "parent_policy_version": parent_version,
            "policy_config": config.pop("policy"),
            "train_config": config,
            "seed": train_config.seed,
            "norm_stats": stats.to_dict(),
            "dataset_versions": list(dataset_versions),
            "updates_total": ema.updates,
            "model": model.state_dict(),
            "ema": ema_state,
        },
        path,
    )
    return version


def load_checkpoint(path: Path | str, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Read a checkpoint written by `save_checkpoint` (tensors moved to `device`)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: unsupported checkpoint format {checkpoint['format']}")
    return checkpoint


def build_policy(checkpoint: dict[str, Any], weights: str = "ema") -> DiffusionPolicy:
    """The network stored in a checkpoint, with its "ema" or raw "model" weights."""
    config_dict = dict(checkpoint["policy_config"])
    config_dict["down_dims"] = tuple(config_dict["down_dims"])
    policy = DiffusionPolicy(
        PolicyConfig(**config_dict), NormStats.from_dict(checkpoint["norm_stats"])
    )
    policy.load_state_dict(checkpoint[weights])
    return policy


def diffusion_loss(
    policy: DiffusionPolicy, scheduler: NoiseScheduler, batch: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Mean squared error of the predicted noise on one batch of training windows."""
    actions = policy.normalizer.normalize("action", batch["actions"])
    cond = policy.condition(batch["images"], batch["proprio"])
    noise = torch.randn_like(actions)
    t = torch.randint(0, scheduler.num_train_steps, (actions.shape[0],), device=actions.device)
    noisy = scheduler.add_noise(actions, noise, t)
    return F.mse_loss(policy.predict_noise(noisy, t, cond).float(), noise)


def train(
    dataset_paths: Sequence[Path | str],
    out_dir: Path | str,
    num_updates: int,
    config: TrainConfig | None = None,
    init_checkpoint: Path | str | None = None,
    device: str = "cuda",
) -> Path:
    """Train a policy for `num_updates` updates and return the checkpoint path.

    From scratch, the normalisation statistics come from `dataset_paths`. When continuing from
    `init_checkpoint`, its network shape, weights, EMA weights and statistics are kept (the
    network's outputs are only meaningful in the scale it was trained in) and a fresh optimiser
    runs its own warm-up and cosine schedule over `num_updates`. The checkpoint records every
    dataset version the weights have been trained on.

    Writes `policy.pt` and `loss.jsonl` (one line per `log_every` updates) to `out_dir`.
    """
    config = config or TrainConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    if init_checkpoint is None:
        stats = compute_norm_stats(dataset_paths)
        policy = DiffusionPolicy(config.policy, stats).to(device)
        ema = EMA(policy, config.ema_power, config.ema_max_decay)
        earlier_versions: list[str] = []
        parent = ""
    else:
        checkpoint = load_checkpoint(init_checkpoint, device)
        stats = NormStats.from_dict(checkpoint["norm_stats"])
        policy = build_policy(checkpoint, "model").to(device)
        ema = EMA(policy, config.ema_power, config.ema_max_decay, checkpoint["updates_total"])
        ema.model.load_state_dict(checkpoint["ema"])
        earlier_versions = checkpoint["dataset_versions"]
        parent = checkpoint["policy_version"]
        config = TrainConfig(**{**asdict(config), "policy": policy.config})

    p = policy.config
    windows = TrainingWindows(dataset_paths, p.n_obs_steps, p.horizon).to(device)
    trained_on = list(dict.fromkeys([*earlier_versions, *windows.dataset_versions]))
    scheduler = NoiseScheduler(p.num_train_steps)
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=config.lr, betas=config.betas, weight_decay=config.weight_decay
    )
    lr_schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda u: lr_factor(u, config.warmup_updates, num_updates)
    )
    sampler = _EpochSampler(len(windows), config.batch_size, config.seed, device)

    policy.train()
    started = time.perf_counter()
    running = torch.zeros((), device=device)
    with open(out_dir / "loss.jsonl", "w", encoding="utf-8") as log:
        for update in range(num_updates):
            batch = windows.batch(sampler.next())
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=config.mixed_precision
            ):
                loss = diffusion_loss(policy, scheduler, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            lr_schedule.step()
            ema.update(policy)
            running += loss.detach()
            done = update + 1
            if done % config.log_every == 0 or done == num_updates:
                count = done % config.log_every or config.log_every
                record = {
                    "update": done,
                    "loss": running.item() / count,
                    # Read after `lr_schedule.step()`: the rate the next update will use.
                    "lr": optimizer.param_groups[0]["lr"],
                    "seconds": round(time.perf_counter() - started, 2),
                }
                log.write(json.dumps(record) + "\n")
                log.flush()
                running.zero_()

    path = out_dir / "policy.pt"
    save_checkpoint(path, policy, ema, stats, config, trained_on, parent)
    return path


class _EpochSampler:
    """Batches of sample indices in seeded random order, a new shuffle per epoch.

    An epoch visits each sample at most once: the last partial batch of a shuffle is dropped, so
    a few samples (fewer than one batch) are left out of each epoch, different ones each time.
    """

    def __init__(self, size: int, batch_size: int, seed: int, device: str):
        self.size = size
        self.batch_size = min(batch_size, size)
        self.device = device
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.empty(0, dtype=torch.long)

    def next(self) -> torch.Tensor:
        if self.order.numel() < self.batch_size:
            self.order = torch.randperm(self.size, generator=self.generator)
        indices, self.order = self.order[: self.batch_size], self.order[self.batch_size :]
        return indices.to(self.device, non_blocking=True)
