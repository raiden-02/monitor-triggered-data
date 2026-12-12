"""Recorded attempts on disk, and the training windows the policy learns from.

Storage: one HDF5 file per dataset version. Each attempt is a group under `attempts/` holding
per-step arrays and per-attempt attributes, so any training sample can be traced back to the
attempt, the step, the look and the programs that produced it (protocol section 7).

Training: only steps where the expert chose the movement are training samples. In this study,
once the expert takes over it finishes the attempt, so the expert steps of an attempt are always
a suffix: the actor column reads 0 ... 0 1 ... 1. Both the writer and the reader check this,
because the action window that starts at an expert step must contain only expert actions.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from mtd.contract import ACTION_DIM, CAMERAS, IMAGE_SIZE, PROPRIO_DIM, TASKS

# The four methods of the protocol's planned comparisons.
PLANNED_METHODS: tuple[str, ...] = ("whole", "novelty_monitor", "failure_monitor", "random_time")
# The method reported apart from them.
ADDED_METHODS: tuple[str, ...] = ("failure_restart",)
# Every method name an attempt may carry: "base" for the base data, then the collection methods.
METHODS: tuple[str, ...] = ("base", *PLANNED_METHODS, *ADDED_METHODS)

ACTOR_POLICY = 0
ACTOR_EXPERT = 1

FORMAT_VERSION = 1
_ATTEMPTS = "attempts"
_IMAGE_SHAPE = (len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3)


@dataclass(frozen=True)
class AttemptInfo:
    """Per-attempt attributes: where the attempt came from and how it ended.

    `policy_version` and `monitor_version` are empty strings when that program did not run,
    `threshold` is NaN when no monitor ran, and `takeover_step` is -1 when the expert never
    took control (0 when the expert drove the whole attempt). `cut` marks an attempt whose
    stored steps stop early because the collection budget ran out; `success` is still the
    outcome of the attempt as it was run.

    `fired_step` is the step at which the monitor fired in the policy's run of this condition,
    when the stored attempt is the expert's rerun of it from step 0 (`takeover_step` is then 0,
    and the versions and threshold are those of the policy run); -1 otherwise.
    """

    seed: int
    look: dict[str, Any]
    method: str
    policy_version: str
    monitor_version: str
    threshold: float
    takeover_step: int
    success: bool
    task: str
    cut: bool = False
    fired_step: int = -1


@dataclass(frozen=True)
class Attempt:
    """One recorded attempt: its attributes and its per-step arrays."""

    info: AttemptInfo
    images: np.ndarray  # (T, cameras, H, W, 3) uint8
    proprio: np.ndarray  # (T, PROPRIO_DIM) float32
    actions: np.ndarray  # (T, ACTION_DIM) float32
    actor: np.ndarray  # (T,) uint8, ACTOR_POLICY or ACTOR_EXPERT
    monitor_score: np.ndarray  # (T,) float32, NaN where no monitor ran


def first_expert_step(actor: np.ndarray) -> int:
    """Index of the first expert step, or -1 if the expert never acted.

    Raises ValueError if the expert steps are not a suffix of the attempt.
    """
    expert = np.flatnonzero(actor == ACTOR_EXPERT)
    if expert.size == 0:
        return -1
    start = int(expert[0])
    if expert.size != actor.shape[0] - start:
        raise ValueError("expert steps must be a suffix of the attempt (0 ... 0 1 ... 1)")
    return start


def _check_attempt(attempt: Attempt) -> None:
    t = attempt.actor.shape[0]
    expected = {
        "images": ((t, *_IMAGE_SHAPE), np.uint8),
        "proprio": ((t, PROPRIO_DIM), np.float32),
        "actions": ((t, ACTION_DIM), np.float32),
        "actor": ((t,), np.uint8),
        "monitor_score": ((t,), np.float32),
    }
    for name, (shape, dtype) in expected.items():
        array = getattr(attempt, name)
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"{name}: expected {shape} {dtype}, got {array.shape} {array.dtype}")
    if t == 0:
        raise ValueError("an attempt needs at least one step")
    if not np.isin(attempt.actor, (ACTOR_POLICY, ACTOR_EXPERT)).all():
        raise ValueError("actor values must be 0 (policy) or 1 (expert)")
    info = attempt.info
    if info.method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {info.method!r}")
    if info.task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {info.task!r}")
    takeover = first_expert_step(attempt.actor)
    if info.takeover_step != takeover:
        raise ValueError(f"takeover_step {info.takeover_step} != first expert step {takeover}")
    if info.fired_step < -1:
        raise ValueError(f"fired_step must be -1 or a step, got {info.fired_step}")
    if info.fired_step >= 0 and info.takeover_step != 0:
        raise ValueError("fired_step marks an expert rerun from step 0, so takeover_step must be 0")


class DatasetWriter:
    """Writes one dataset version to a new HDF5 file.

    Use as a context manager:

        with DatasetWriter(path, "v-abc", {"budget": 4000}) as writer:
            writer.add(attempt)
    """

    def __init__(self, path: Path | str, version_id: str, creation_config: dict[str, Any]):
        self._file = h5py.File(path, "w-")  # never overwrite an existing version
        self._file.attrs["format_version"] = FORMAT_VERSION
        self._file.attrs["version_id"] = version_id
        self._file.attrs["creation_config"] = json.dumps(creation_config, sort_keys=True)
        self._attempts = self._file.create_group(_ATTEMPTS)

    def add(self, attempt: Attempt) -> str:
        """Validate and append one attempt; returns its name inside the file."""
        _check_attempt(attempt)
        name = f"{len(self._attempts):06d}"
        group = self._attempts.create_group(name)
        t = attempt.actor.shape[0]
        # One chunk per few steps keeps reads of a whole attempt fast and compression effective;
        # shuffle groups bytes of equal significance, which helps gzip on images.
        group.create_dataset(
            "images",
            data=attempt.images,
            chunks=(min(t, 16), *_IMAGE_SHAPE),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )
        for key in ("proprio", "actions", "actor", "monitor_score"):
            group.create_dataset(key, data=getattr(attempt, key))
        attrs = asdict(attempt.info)
        attrs["look"] = json.dumps(attrs["look"], sort_keys=True)
        group.attrs.update(attrs)
        return name

    def close(self) -> None:
        """Flush and close the file."""
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class DatasetReader:
    """Reads one dataset version written by `DatasetWriter`."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._file = h5py.File(path, "r")
        if self._file.attrs["format_version"] != FORMAT_VERSION:
            raise ValueError(f"{path}: unsupported format {self._file.attrs['format_version']}")
        self.version_id: str = str(self._file.attrs["version_id"])
        self.creation_config: dict[str, Any] = json.loads(self._file.attrs["creation_config"])
        self._attempts = self._file[_ATTEMPTS]

    def attempt_names(self) -> list[str]:
        """Names of all attempts, in recording order."""
        return sorted(self._attempts.keys())

    def info(self, name: str) -> AttemptInfo:
        """Attributes of one attempt."""
        attrs = dict(self._attempts[name].attrs)
        return AttemptInfo(
            seed=int(attrs["seed"]),
            look=json.loads(attrs["look"]),
            method=str(attrs["method"]),
            policy_version=str(attrs["policy_version"]),
            monitor_version=str(attrs["monitor_version"]),
            threshold=float(attrs["threshold"]),
            takeover_step=int(attrs["takeover_step"]),
            success=bool(attrs["success"]),
            task=str(attrs["task"]),
            # A format 1 file may lack these two attributes; its attempts then read as not cut
            # and not a rerun.
            cut=bool(attrs.get("cut", False)),
            fired_step=int(attrs.get("fired_step", -1)),
        )

    def array(self, name: str, key: str) -> np.ndarray:
        """One per-step array of one attempt (e.g. "actor"), without reading the others."""
        return self._attempts[name][key][()]

    def load(self, name: str, start: int = 0) -> Attempt:
        """One attempt from step `start` to its end (all steps by default)."""
        group = self._attempts[name]
        arrays = {k: group[k][start:] for k in ("images", "proprio", "actions", "actor")}
        return Attempt(info=self.info(name), monitor_score=group["monitor_score"][start:], **arrays)

    def expert_step_count(self) -> int:
        """Number of expert steps in the file: the unit the study's budgets are counted in."""
        return sum(
            int((self.array(n, "actor") == ACTOR_EXPERT).sum()) for n in self.attempt_names()
        )

    def close(self) -> None:
        """Close the file."""
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@dataclass(frozen=True)
class NormStats:
    """Per-dimension minimum and maximum of actions and proprio, for scaling to [-1, 1]."""

    action_min: np.ndarray
    action_max: np.ndarray
    proprio_min: np.ndarray
    proprio_max: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        """Plain lists, safe to store in a checkpoint."""
        return {k: np.asarray(v, dtype=np.float64).tolist() for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> NormStats:
        """Inverse of `to_dict`."""
        return cls(**{k: np.asarray(v, dtype=np.float32) for k, v in data.items()})


def compute_norm_stats(paths: Sequence[Path | str]) -> NormStats:
    """Min and max over the given files.

    Actions come from expert steps only, because those are the training targets. Proprio comes
    from every step, because policy steps also appear in the observation history.
    """
    actions, proprio = [], []
    for path in paths:
        with DatasetReader(path) as reader:
            for name in reader.attempt_names():
                expert = reader.array(name, "actor") == ACTOR_EXPERT
                actions.append(reader.array(name, "actions")[expert])
                proprio.append(reader.array(name, "proprio"))
    all_actions = np.concatenate(actions)
    all_proprio = np.concatenate(proprio)
    if all_actions.shape[0] == 0:
        raise ValueError("no expert steps in the given files")
    return NormStats(
        action_min=all_actions.min(0),
        action_max=all_actions.max(0),
        proprio_min=all_proprio.min(0),
        proprio_max=all_proprio.max(0),
    )


@dataclass(frozen=True)
class SampleSource:
    """Where one training sample came from."""

    dataset_version: str
    attempt: str
    step: int
    info: AttemptInfo


class TrainingWindows(Dataset):
    """Training windows from one or more dataset files, held in memory.

    A sample is anchored at one expert step t of an attempt:
      - the observations at the `n_obs_steps` steps that end at t (step 0 stands in for the
        steps before it),
      - the `horizon` expert actions from t on (the last action repeats past the attempt's end).

    Only the steps from `n_obs_steps - 1` before the first expert step to the end of each attempt
    are loaded: earlier policy steps are never part of a window. Images stay uint8 (about 42 KB
    per step).
    """

    def __init__(self, paths: Sequence[Path | str], n_obs_steps: int = 2, horizon: int = 16):
        self.n_obs_steps = n_obs_steps
        self.horizon = horizon
        images, proprio, actions = [], [], []
        anchor, seg_start, seg_end = [], [], []  # per sample, indices into the step arrays
        self._sources: list[tuple[int, int, int]] = []  # per sample: file, attempt, step
        self.dataset_versions: list[str] = []
        self.expert_steps: dict[str, int] = {}  # per dataset version
        self._infos: list[list[AttemptInfo]] = []
        self._names: list[list[str]] = []
        offset = 0
        for file_index, path in enumerate(paths):
            with DatasetReader(path) as reader:
                if reader.version_id in self.expert_steps:
                    raise ValueError(f"dataset version {reader.version_id} given twice")
                self.dataset_versions.append(reader.version_id)
                names = reader.attempt_names()
                self._names.append(names)
                self._infos.append([reader.info(n) for n in names])
                count = 0
                for attempt_index, name in enumerate(names):
                    takeover = first_expert_step(reader.array(name, "actor"))
                    if takeover < 0:
                        continue
                    start = max(takeover - (self.n_obs_steps - 1), 0)
                    attempt = reader.load(name, start)
                    length = attempt.actor.shape[0]
                    images.append(attempt.images)
                    proprio.append(attempt.proprio)
                    actions.append(attempt.actions)
                    for step in range(takeover, start + length):
                        anchor.append(offset + step - start)
                        seg_start.append(offset)
                        seg_end.append(offset + length - 1)
                        self._sources.append((file_index, attempt_index, step))
                    count += start + length - takeover
                    offset += length
                self.expert_steps[reader.version_id] = count
        if not anchor:
            raise ValueError("no expert steps in the given files")
        self.images = torch.from_numpy(np.concatenate(images))
        self.proprio = torch.from_numpy(np.concatenate(proprio))
        self.actions = torch.from_numpy(np.concatenate(actions))
        self._anchor = torch.tensor(anchor)
        self._seg_start = torch.tensor(seg_start)
        self._seg_end = torch.tensor(seg_end)

    def __len__(self) -> int:
        return self._anchor.shape[0]

    def to(self, device: torch.device | str) -> TrainingWindows:
        """Move the step arrays to `device`, so batches are gathered there without copies."""
        for name in ("images", "proprio", "actions", "_anchor", "_seg_start", "_seg_end"):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def batch(self, indices: torch.Tensor) -> dict[str, torch.Tensor]:
        """Gather samples at once (indices on the same device as the data).

        Returns images (B, n_obs, cameras, H, W, 3) uint8, proprio (B, n_obs, PROPRIO_DIM),
        actions (B, horizon, ACTION_DIM).
        """
        anchor = self._anchor[indices, None]
        obs_offsets = torch.arange(1 - self.n_obs_steps, 1, device=anchor.device)
        obs_idx = torch.maximum(anchor + obs_offsets, self._seg_start[indices, None])
        act_offsets = torch.arange(self.horizon, device=anchor.device)
        act_idx = torch.minimum(anchor + act_offsets, self._seg_end[indices, None])
        return {
            "images": self.images[obs_idx],
            "proprio": self.proprio[obs_idx],
            "actions": self.actions[act_idx],
        }

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.batch(torch.tensor([index], device=self._anchor.device))
        return {k: v[0] for k, v in sample.items()}

    def trace(self, index: int) -> SampleSource:
        """The dataset version, attempt and step that sample `index` is anchored at."""
        file_index, attempt_index, step = self._sources[index]
        return SampleSource(
            dataset_version=self.dataset_versions[file_index],
            attempt=self._names[file_index][attempt_index],
            step=step,
            info=self._infos[file_index][attempt_index],
        )
