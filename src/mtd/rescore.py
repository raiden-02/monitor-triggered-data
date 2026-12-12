"""The monitor's score computed again from recorded pictures, and checked against the recording.

A recorded attempt holds the monitor's score only for the steps it scored live: the policy's
steps, up to the expert's takeover. The attempt viewer and the study video also show the score
past that point, so they score the recorded pictures and hand numbers again with the same policy
and monitor (a `Scorer`). The recorded values are kept, and the computed ones must agree with
them on every step both cover, which shows that the computed ones belong to the same attempt.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping

import numpy as np
import torch

from mtd.monitor import RNDMonitor
from mtd.policy.runner import BatchedPolicyRunner
from mtd.rollout import recorded_features
from mtd.study import FIRST_POLICY, monitor_path, policy_dir

# Largest relative difference allowed between a recorded score and the same step scored again.
SCORE_TOLERANCE = 1e-3

# Monitor scores of the steps of one recorded attempt, from its images (T, cameras, H, W, 3) and
# proprio (T, PROPRIO_DIM).
Scorer = Callable[[np.ndarray, np.ndarray], np.ndarray]


def first_policy_scorer(study_seed: int) -> Scorer:
    """Scores recorded steps the way the failure monitor scored them live, on the CPU.

    Sets torch to one thread for the whole process, not only for this scorer: with one thread,
    floating-point sums run in the same order every time, so the scores, and the files written
    from them, are the same from run to run.
    """
    torch.set_num_threads(1)
    checkpoint = policy_dir(study_seed, FIRST_POLICY) / "policy.pt"
    runner = BatchedPolicyRunner(checkpoint, num_envs=1, device="cpu")
    monitor = RNDMonitor.load(monitor_path(study_seed, "failure"), device="cpu")

    def score(images: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        return monitor.score(recorded_features(runner, images, proprio))

    return score


def score_prefix(scores: np.ndarray) -> np.ndarray:
    """The scores before the first NaN: the steps at which the monitor scored the policy.

    The monitor scores only while the policy moves the hand, and the expert, once it takes over,
    drives to the end; a score after a NaN means the file is not laid out that way.
    """
    missing = np.flatnonzero(np.isnan(scores))
    if missing.size == 0:
        return scores
    end = int(missing[0])
    if not np.isnan(scores[end:]).all():
        raise ValueError(f"monitor score resumes after the first missing step {end}")
    return scores[:end]


def joined_score(recorded: np.ndarray, computed: np.ndarray) -> tuple[np.ndarray, float]:
    """The recorded scores, continued by the computed ones past their end.

    Returns the series and the largest relative difference on the steps both cover. Raises
    ValueError if it exceeds `SCORE_TOLERANCE`: the two would not be the same policy attempt.
    """
    overlap = min(len(recorded), len(computed))
    expected = recorded[:overlap].astype(np.float64)
    differences = np.abs(computed[:overlap] - expected) / np.abs(expected)
    largest = float(differences.max(initial=0.0))
    if largest > SCORE_TOLERANCE:
        step = int(differences.argmax())
        raise ValueError(f"computed score differs from the recorded one by {largest:.2e} at {step}")
    return np.concatenate([recorded.astype(np.float64), computed[len(recorded) :]]), largest


def check_same_start(starts: Mapping[str, tuple[int, dict]]) -> None:
    """Raises ValueError unless every attempt has the same `(seed, look)`.

    Attempts that start alike and are moved by the same policy are the same attempt until one of
    them hands over, so one attempt's recorded score can stand for another's.
    """
    if len({json.dumps(start, sort_keys=True) for start in starts.values()}) > 1:
        seeds = {method: seed for method, (seed, _) in starts.items()}
        raise ValueError(f"the attempts of one situation start differently: seeds {seeds}")
