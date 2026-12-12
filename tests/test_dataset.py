"""Storage round trip, the suffix rule, training windows, tracing and normalisation."""

from __future__ import annotations

import math
from dataclasses import replace

import h5py
import numpy as np
import pytest
import torch

from mtd.contract import ACTION_DIM, CAMERAS, IMAGE_SIZE, PROPRIO_DIM
from mtd.dataset import (
    Attempt,
    AttemptInfo,
    DatasetReader,
    DatasetWriter,
    TrainingWindows,
    compute_norm_stats,
    first_expert_step,
)
from mtd.policy.model import Normalizer


def make_attempt(
    length: int, takeover: int, seed: int = 0, method: str = "failure_monitor"
) -> Attempt:
    """An attempt whose arrays encode their own step number, so windows can be checked exactly."""
    rng = np.random.default_rng(seed)
    steps = np.arange(length, dtype=np.float32)
    actor = np.zeros(length, np.uint8)
    if takeover >= 0:
        actor[takeover:] = 1
    images = rng.integers(0, 256, (length, len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
    return Attempt(
        info=AttemptInfo(
            seed=seed,
            look={"light": 0.5, "camera_shift": [0.0, 0.01, 0.0]},
            method=method,
            policy_version="p-1",
            monitor_version="m-1",
            threshold=0.7,
            takeover_step=takeover,
            success=True,
            task="Lift",
        ),
        images=images,
        proprio=np.repeat(steps[:, None], PROPRIO_DIM, 1) + seed * 1000,
        actions=np.repeat(steps[:, None], ACTION_DIM, 1) + seed * 1000,
        actor=actor,
        monitor_score=np.full(length, np.nan, np.float32),
    )


def write(path, version: str, attempts: list[Attempt]) -> None:
    with DatasetWriter(path, version, {"budget": 4000, "look_ranges": "collection"}) as writer:
        for attempt in attempts:
            writer.add(attempt)


def test_attempt_round_trips_through_the_file(tmp_path):
    attempt = make_attempt(12, 5, seed=3)
    write(tmp_path / "a.hdf5", "v-a", [attempt])
    with DatasetReader(tmp_path / "a.hdf5") as reader:
        assert reader.version_id == "v-a"
        assert reader.creation_config == {"budget": 4000, "look_ranges": "collection"}
        (name,) = reader.attempt_names()
        loaded = reader.load(name)
        assert loaded.info == attempt.info
        for key in ("images", "proprio", "actions", "actor"):
            np.testing.assert_array_equal(getattr(loaded, key), getattr(attempt, key))
        assert np.isnan(loaded.monitor_score).all()
        assert reader.expert_step_count() == 7


def test_fired_step_round_trip_and_default(tmp_path):
    rerun = make_attempt(6, 0, method="failure_restart")
    rerun = Attempt(**{**rerun.__dict__, "info": replace(rerun.info, fired_step=31)})
    write(tmp_path / "a.hdf5", "v-a", [rerun, make_attempt(5, 2, seed=1)])
    with h5py.File(tmp_path / "a.hdf5", "r+") as file:
        # Stands for a file whose attempts do not store the attribute.
        del file["attempts/000001"].attrs["fired_step"]
    with DatasetReader(tmp_path / "a.hdf5") as reader:
        assert reader.info("000000") == rerun.info
        assert reader.info("000001").fired_step == -1


def test_fired_step_needs_an_expert_attempt_from_step_0(tmp_path):
    takeover_later = make_attempt(6, 2)
    no_expert = make_attempt(6, -1)
    with DatasetWriter(tmp_path / "a.hdf5", "v-a", {}) as writer:
        for attempt in (takeover_later, no_expert):
            fired = replace(attempt.info, fired_step=20)
            with pytest.raises(ValueError, match="fired_step"):
                writer.add(Attempt(**{**attempt.__dict__, "info": fired}))
        below = replace(no_expert.info, fired_step=-2)
        with pytest.raises(ValueError, match="fired_step"):
            writer.add(Attempt(**{**no_expert.__dict__, "info": below}))


def test_existing_file_is_never_overwritten(tmp_path):
    write(tmp_path / "a.hdf5", "v-a", [make_attempt(4, 0)])
    with pytest.raises(FileExistsError):
        DatasetWriter(tmp_path / "a.hdf5", "v-b", {})


def test_first_expert_step_requires_the_expert_steps_to_form_a_suffix():
    assert first_expert_step(np.array([0, 0, 1, 1], np.uint8)) == 2
    assert first_expert_step(np.array([0, 0, 0], np.uint8)) == -1
    assert first_expert_step(np.array([1, 1], np.uint8)) == 0
    with pytest.raises(ValueError, match="suffix"):
        first_expert_step(np.array([0, 1, 0, 1], np.uint8))


def test_writer_rejects_bad_attempts(tmp_path):
    good = make_attempt(6, 2)
    interleaved = good.actor.copy()
    interleaved[4] = 0
    wrong_takeover = AttemptInfo(**{**good.info.__dict__, "takeover_step": 3})
    with DatasetWriter(tmp_path / "a.hdf5", "v-a", {}) as writer:
        with pytest.raises(ValueError, match="suffix"):
            writer.add(Attempt(**{**good.__dict__, "actor": interleaved}))
        with pytest.raises(ValueError, match="takeover_step"):
            writer.add(Attempt(**{**good.__dict__, "info": wrong_takeover}))
        with pytest.raises(ValueError, match="images"):
            writer.add(Attempt(**{**good.__dict__, "images": good.images[:, :1]}))


def test_windows_pad_and_train_only_on_expert_steps(tmp_path):
    # 10 steps, expert from step 6: samples are steps 6..9.
    write(tmp_path / "a.hdf5", "v-a", [make_attempt(10, 6), make_attempt(5, -1, seed=1)])
    windows = TrainingWindows([tmp_path / "a.hdf5"], n_obs_steps=2, horizon=16)
    assert len(windows) == 4
    first = windows[0]
    assert first["images"].shape == (2, len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3)
    assert first["images"].dtype == torch.uint8
    # Previous observation is the last policy step; actions are expert steps 6..9 then repeats.
    np.testing.assert_array_equal(first["proprio"][:, 0].numpy(), [5, 6])
    np.testing.assert_array_equal(first["actions"][:, 0].numpy(), [6, 7, 8, 9] + [9] * 12)
    last = windows[3]
    np.testing.assert_array_equal(last["proprio"][:, 0].numpy(), [8, 9])
    np.testing.assert_array_equal(last["actions"][:, 0].numpy(), [9] * 16)


def test_windows_hold_the_whole_observation_history_before_the_takeover(tmp_path):
    # Expert from step 6 of 10, and from step 1 of 5 (fewer earlier steps than the history needs).
    write(tmp_path / "a.hdf5", "v-a", [make_attempt(10, 6), make_attempt(5, 1, seed=1)])
    three = TrainingWindows([tmp_path / "a.hdf5"], n_obs_steps=3)
    np.testing.assert_array_equal(three[0]["proprio"][:, 0].numpy(), [4, 5, 6])
    np.testing.assert_array_equal(three[4]["proprio"][:, 0].numpy(), [1000, 1000, 1001])
    two = TrainingWindows([tmp_path / "a.hdf5"], n_obs_steps=2)
    assert [two[i]["proprio"][:, 0].tolist() for i in range(len(two))] == [
        [5, 6],
        [6, 7],
        [7, 8],
        [8, 9],
        [1000, 1001],
        [1001, 1002],
        [1002, 1003],
        [1003, 1004],
    ]


def test_first_step_repeats_as_its_own_history(tmp_path):
    write(tmp_path / "a.hdf5", "v-a", [make_attempt(3, 0, method="whole")])
    windows = TrainingWindows([tmp_path / "a.hdf5"])
    sample = windows[0]
    np.testing.assert_array_equal(sample["proprio"][:, 0].numpy(), [0, 0])
    assert torch.equal(sample["images"][0], sample["images"][1])


def test_combined_files_trace_and_count(tmp_path):
    write(tmp_path / "a.hdf5", "v-a", [make_attempt(8, 0, seed=1, method="whole")])
    write(tmp_path / "b.hdf5", "v-b", [make_attempt(9, 6, seed=2), make_attempt(7, 4, seed=3)])
    windows = TrainingWindows([tmp_path / "a.hdf5", tmp_path / "b.hdf5"])
    assert windows.expert_steps == {"v-a": 8, "v-b": 6}
    assert len(windows) == 14
    # Every sample traces back to a step whose stored values match the sample.
    for index in range(len(windows)):
        source = windows.trace(index)
        sample = windows[index]
        expected = source.info.seed * 1000 + source.step
        assert sample["actions"][0, 0].item() == expected
        assert sample["proprio"][-1, 0].item() == expected
        assert source.step >= source.info.takeover_step
    source = windows.trace(11)  # after 8 from v-a and 3 from v-b attempt 0
    assert (source.dataset_version, source.attempt, source.step) == ("v-b", "000001", 4)
    assert source.info.method == "failure_monitor" and source.info.seed == 3
    assert source.info.look["light"] == 0.5
    with DatasetReader(tmp_path / "b.hdf5") as reader:
        assert reader.expert_step_count() == 6


def test_batch_matches_single_samples(tmp_path):
    write(tmp_path / "a.hdf5", "v-a", [make_attempt(9, 3), make_attempt(4, 0, seed=1)])
    windows = TrainingWindows([tmp_path / "a.hdf5"])
    batch = windows.batch(torch.tensor([5, 0, 7]))
    for row, index in enumerate([5, 0, 7]):
        for key, value in windows[index].items():
            assert torch.equal(batch[key][row], value)


def test_norm_stats_and_constant_dimension(tmp_path):
    attempt = make_attempt(6, 2)
    attempt.actions[:, 3] = 0.25  # never changes
    write(tmp_path / "a.hdf5", "v-a", [attempt])
    stats = compute_norm_stats([tmp_path / "a.hdf5"])
    # Actions over expert steps 2..5 only; proprio over all steps.
    assert stats.action_min[0] == 2 and stats.action_max[0] == 5
    assert stats.proprio_min[0] == 0 and stats.proprio_max[0] == 5
    normalizer = Normalizer(stats)
    actions = torch.from_numpy(attempt.actions[2:])
    scaled = normalizer.normalize("action", actions)
    assert scaled[:, 0].min() == -1 and scaled[:, 0].max() == 1
    assert torch.all(scaled[:, 3] == 0)
    assert torch.allclose(normalizer.unnormalize("action", scaled), actions)
    restored = type(stats).from_dict(stats.to_dict())
    np.testing.assert_array_equal(restored.action_max, stats.action_max)


def test_monitor_score_round_trips_infinite_values(tmp_path):
    attempt = make_attempt(4, 2)
    attempt.monitor_score[:] = [0.1, 0.2, math.inf, 0.4]
    write(tmp_path / "a.hdf5", "v-a", [attempt])
    with DatasetReader(tmp_path / "a.hdf5") as reader:
        np.testing.assert_array_equal(
            reader.array("000000", "monitor_score"), attempt.monitor_score
        )
