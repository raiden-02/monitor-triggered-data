"""Noise schedule, training, checkpoints and the runners."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mtd.contract import ACTION_DIM, CAMERAS, IMAGE_SIZE, PROPRIO_DIM, Obs
from mtd.dataset import Attempt, AttemptInfo, DatasetWriter
from mtd.policy.model import PolicyConfig
from mtd.policy.runner import BatchedPolicyRunner, PolicyRunner
from mtd.policy.scheduler import NoiseScheduler
from mtd.policy.train import TrainConfig, load_checkpoint, read_loss_log, train

gpu = pytest.mark.gpu

# A small U-Net keeps the tests quick; the picture encoders are the full ResNet-18s.
TINY = PolicyConfig(down_dims=(32, 64, 128), step_embed_dim=32)


def test_alpha_bars_fall_from_one_to_zero():
    abar = NoiseScheduler(100).alpha_bars
    assert abar.shape == (100,)
    assert torch.all(abar[1:] < abar[:-1])
    assert abar[0] > 0.999 and abar[-1] < 1e-3


def test_inference_timesteps_start_at_the_noisiest_step():
    assert NoiseScheduler(100).inference_timesteps(10) == [99, 89, 79, 69, 59, 49, 39, 29, 19, 9]


def test_noise_removed_with_true_noise_recovers_input():
    scheduler = NoiseScheduler(100)
    x0 = torch.rand(64, 16, ACTION_DIM) * 2 - 1
    noise = torch.randn_like(x0)
    t = torch.randint(0, 100, (64,))
    noisy = scheduler.add_noise(x0, noise, t)
    abar = scheduler.alpha_bars[t].view(-1, 1, 1)
    recovered = (noisy - (1 - abar).sqrt() * noise) / abar.sqrt()
    torch.testing.assert_close(recovered, x0, atol=1e-3, rtol=0)


def test_ddim_with_perfect_noise_predictor_recovers_data():
    scheduler = NoiseScheduler(100)
    x0 = torch.rand(8, 16, ACTION_DIM, dtype=torch.float64) * 2 - 1
    abars = scheduler.alpha_bars.double()

    def perfect(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        abar = abars[t].view(-1, 1, 1)
        return (x - abar.sqrt() * x0) / (1 - abar).sqrt()

    sampled = scheduler.sample(perfect, torch.randn_like(x0), num_inference_steps=10)
    torch.testing.assert_close(sampled, x0, atol=1e-6, rtol=0)


def synthetic_attempt(rng: np.random.Generator, length: int, seed: int) -> tuple[Attempt, float]:
    """An expert attempt whose correct action depends on a colour in camera 0 and the proprio.

    A centred square's colour encodes a value v in [-1, 1]; camera 1 is noise. The proprio is
    constant over the attempt, so the whole 16-step action window is predictable.
    """
    v = float(rng.uniform(-1, 1))
    images = rng.integers(0, 256, (length, len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
    images[:, 0] = 60
    square = slice(22, 62)
    images[:, 0, square, square, 0] = round(127 + 120 * v)
    images[:, 0, square, square, 2] = round(127 - 120 * v)
    p = rng.uniform(-1, 1, PROPRIO_DIM).astype(np.float32)
    action = np.array([v, p[0], -v, 0.5 * p[1], 0.2, -0.2, 0.0], np.float32)
    attempt = Attempt(
        info=AttemptInfo(
            seed=seed,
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
        proprio=np.tile(p, (length, 1)),
        actions=np.tile(action, (length, 1)),
        actor=np.ones(length, np.uint8),
        monitor_score=np.full(length, np.nan, np.float32),
    )
    return attempt, v


def write_synthetic(path, version: str, attempts: int, seed: int) -> list[Attempt]:
    rng = np.random.default_rng(seed)
    made = [synthetic_attempt(rng, 12, seed * 100 + i)[0] for i in range(attempts)]
    with DatasetWriter(path, version, {"synthetic": True}) as writer:
        for attempt in made:
            writer.add(attempt)
    return made


@pytest.fixture(scope="module")
def overfit(tmp_path_factory):
    """A tiny policy trained to fit 24 synthetic attempts."""
    root = tmp_path_factory.mktemp("overfit")
    attempts = write_synthetic(root / "data.hdf5", "v-synthetic", attempts=24, seed=0)
    config = TrainConfig(batch_size=64, lr=1e-3, warmup_updates=50, policy=TINY, log_every=50)
    checkpoint = train([root / "data.hdf5"], root / "run", num_updates=1200, config=config)
    return checkpoint, attempts


@gpu
def test_overfit_uses_pictures_and_proprio(overfit):
    checkpoint, attempts = overfit
    runner = BatchedPolicyRunner(checkpoint, num_envs=len(attempts))
    runner.reset(seeds=list(range(len(attempts))))
    images = np.stack([a.images[0] for a in attempts])
    proprio = np.stack([a.proprio[0] for a in attempts])
    predicted = runner.act(images, proprio)
    targets = np.stack([a.actions[0] for a in attempts])
    error = np.abs(predicted - targets).mean()
    print(f"overfit mean absolute action error: {error:.4f}, per dimension:")
    print(np.abs(predicted - targets).mean(0).round(4))
    assert error < 0.1
    # The colour-coded dimension spans [-1, 1]; fitting it means the picture is being read.
    assert np.abs(predicted[:, 0] - targets[:, 0]).mean() < 0.15
    losses = [record["loss"] for record in read_loss_log(checkpoint.parent)]
    assert losses[-1] < losses[0] / 5


@gpu
def test_checkpoint_continue_records_lineage(tmp_path):
    write_synthetic(tmp_path / "a.hdf5", "v-a", attempts=3, seed=1)
    write_synthetic(tmp_path / "b.hdf5", "v-b", attempts=3, seed=2)
    config = TrainConfig(batch_size=8, warmup_updates=2, policy=TINY, log_every=2)
    first = train([tmp_path / "a.hdf5"], tmp_path / "first", num_updates=4, config=config)
    second = train(
        [tmp_path / "a.hdf5", tmp_path / "b.hdf5"],
        tmp_path / "second",
        num_updates=6,
        config=config,
        init_checkpoint=first,
    )
    before, after = load_checkpoint(first), load_checkpoint(second)
    assert before["dataset_versions"] == ["v-a"]
    assert after["dataset_versions"] == ["v-a", "v-b"]
    assert after["parent_policy_version"] == before["policy_version"]
    assert after["policy_version"] != before["policy_version"]
    assert after["updates_total"] == 10
    assert after["norm_stats"] == before["norm_stats"]
    assert after["seed"] == config.seed
    log = read_loss_log(tmp_path / "second")
    assert [r["update"] for r in log] == [2, 4, 6]
    # Loading gives back the same network: same version for the same weights.
    assert PolicyRunner(second).policy_version == after["policy_version"]


def random_observations(steps: int, envs: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    shape = (envs, len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3)
    return [
        (
            rng.integers(0, 256, shape, np.uint8),
            rng.uniform(-1, 1, (envs, PROPRIO_DIM)).astype(np.float32),
        )
        for _ in range(steps)
    ]


@gpu
def test_runner_replans_every_eight_steps(overfit):
    runner = PolicyRunner(overfit[0])
    runner.reset(seed=0)
    counts = []
    for images, proprio in random_observations(20, 1, seed=0):
        runner.act(Obs(images[0], proprio[0]))
        counts.append(runner.replans)
    assert counts == [1] * 8 + [2] * 8 + [3] * 4


@gpu
def test_batched_runner_agrees_with_single_runner(overfit):
    seeds = [11, 12, 13]
    observations = random_observations(12, len(seeds), seed=1)
    batched = BatchedPolicyRunner(overfit[0], num_envs=len(seeds))
    batched.reset(seeds)
    batched_actions = np.stack([batched.act(images, proprio) for images, proprio in observations])
    for env, seed in enumerate(seeds):
        single = PolicyRunner(overfit[0])
        for _ in range(2):  # the same seed replays the same attempt
            single.reset(seed)
            actions = np.stack([single.act(Obs(i[env], p[env])) for i, p in observations])
            # Kernels for different batch sizes sum in different orders, hence the tolerance.
            np.testing.assert_allclose(actions, batched_actions[:, env], atol=1e-4)


@gpu
def test_embed_reads_history_without_changing_it(overfit):
    observations = [Obs(i[0], p[0]) for i, p in random_observations(10, 1, seed=2)]
    plain, probed = PolicyRunner(overfit[0]), PolicyRunner(overfit[0])
    plain.reset(seed=4)
    probed.reset(seed=4)
    for obs in observations:
        vector = probed.embed(obs)
        assert vector.shape == (TINY.cond_dim,)
        np.testing.assert_array_equal(probed.act(obs), plain.act(obs))
    # The first step's history repeats the first observation.
    probed.reset(seed=4)
    first = probed.embed(observations[0])
    half = TINY.obs_feature_dim
    np.testing.assert_allclose(first[:half], first[half:], atol=1e-6)
