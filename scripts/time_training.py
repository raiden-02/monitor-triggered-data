"""Measure training speed, memory and replanning time of the default policy on synthetic data.

The data is shaped like the study's (8,000 expert steps of two 84 x 84 pictures), so the numbers
predict how long one policy training takes on this machine.

    uv run python scripts/time_training.py
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from mtd.contract import ACTION_DIM, CAMERAS, IMAGE_SIZE, PROPRIO_DIM, Obs
from mtd.dataset import Attempt, AttemptInfo, DatasetWriter
from mtd.policy.runner import BatchedPolicyRunner, PolicyRunner
from mtd.policy.train import TrainConfig, build_policy, load_checkpoint, read_loss_log, train


def write_synthetic(path: Path, steps: int, attempt_length: int, seed: int) -> None:
    """Expert attempts with smooth pictures plus sensor-like noise, so compression is realistic."""
    rng = np.random.default_rng(seed)
    ramp = np.linspace(0, 255, IMAGE_SIZE, dtype=np.float32)
    with DatasetWriter(path, "v-timing", {"synthetic_steps": steps}) as writer:
        for index in range(steps // attempt_length):
            base = (ramp[:, None, None] + ramp[None, :, None] * rng.uniform(0.2, 1, 3)) / 2
            noise = rng.normal(0, 6, (attempt_length, len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3))
            images = np.clip(base + noise, 0, 255).astype(np.uint8)
            writer.add(
                Attempt(
                    info=AttemptInfo(
                        seed=index,
                        look={},
                        method="whole",
                        policy_version="",
                        monitor_version="",
                        threshold=float("nan"),
                        takeover_step=0,
                        success=True,
                        task="Lift",
                    ),
                    images=images,
                    proprio=rng.normal(size=(attempt_length, PROPRIO_DIM)).astype(np.float32),
                    actions=rng.uniform(-1, 1, (attempt_length, ACTION_DIM)).astype(np.float32),
                    actor=np.ones(attempt_length, np.uint8),
                    monitor_score=np.full(attempt_length, np.nan, np.float32),
                )
            )


def replan_seconds(observe: Callable[..., None], repeats: int) -> float:
    """Median wall time of one `act` call that samples a new plan (forced by a reset)."""
    times = []
    for repeat in range(repeats + 2):
        observe(reset=True)
        start = time.perf_counter()
        observe(reset=False)  # `act` returns numpy, so the GPU work has finished
        if repeat >= 2:  # the first calls include one-off kernel loading
            times.append(time.perf_counter() - start)
    return statistics.median(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--study-updates", type=int, default=30000)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA device")

    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "synthetic.hdf5"
        start = time.perf_counter()
        write_synthetic(data, args.steps, attempt_length=200, seed=0)
        size_mb = data.stat().st_size / 1e6
        print(f"wrote {args.steps} steps ({size_mb:.0f} MB) in {time.perf_counter() - start:.1f} s")

        torch.cuda.reset_peak_memory_stats()
        log_every = 50
        config = TrainConfig(batch_size=64, mixed_precision=True, log_every=log_every)
        start = time.perf_counter()
        checkpoint = train([data], Path(tmp) / "run", args.updates, config)
        total = time.perf_counter() - start
        peak_gb = torch.cuda.max_memory_allocated() / 2**30
        log = read_loss_log(Path(tmp) / "run")
        # Rate between the first and last log lines, which excludes start-up and data loading.
        rate = (log[-1]["update"] - log[0]["update"]) / (log[-1]["seconds"] - log[0]["seconds"])

        policy = build_policy(load_checkpoint(checkpoint))
        encoder = sum(p.numel() for p in policy.encoder.parameters())
        unet = sum(p.numel() for p in policy.unet.parameters())
        print(f"parameters: encoder {encoder / 1e6:.2f} M, U-Net {unet / 1e6:.2f} M")
        print(f"training run of {args.updates} updates: {total:.1f} s including start-up")
        print(f"training: {rate:.2f} updates/s at batch 64, bf16 mixed precision")
        print(f"peak GPU memory (training, including the data on the GPU): {peak_gb:.2f} GiB")

        rng = np.random.default_rng(1)
        shape = (len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3)
        single = PolicyRunner(checkpoint)
        obs = Obs(rng.integers(0, 256, shape, np.uint8), np.zeros(PROPRIO_DIM, np.float32))

        def observe_single(reset: bool) -> None:
            if reset:
                single.reset(0)
            else:
                single.act(obs)

        envs = 16
        batched = BatchedPolicyRunner(checkpoint, envs)
        images = rng.integers(0, 256, (envs, *shape), np.uint8)
        proprio = np.zeros((envs, PROPRIO_DIM), np.float32)

        def observe_batched(reset: bool) -> None:
            if reset:
                batched.reset(list(range(envs)))
            else:
                batched.act(images, proprio)

        one = replan_seconds(observe_single, repeats=20)
        many = replan_seconds(observe_batched, repeats=20)
        print(f"replan, 1 environment: {one * 1e3:.1f} ms")
        print(f"replan, {envs} environments at once: {many * 1e3:.1f} ms")

        hours = args.study_updates / rate / 3600
        print(f"estimate: {args.study_updates} updates take {hours:.2f} h at this rate")


if __name__ == "__main__":
    main()
