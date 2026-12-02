"""The attempt viewer's data: a few starting situations, recorded under every collection method.

The viewer (viewer/index.html) replays one starting situation as five recorded attempts side by
side, in step with the monitor's score, and shows where each method's expert steps went. It
reads one JSON file and, per situation and method, one sprite sheet of camera frames. Everything
here is read from one study seed's run files (layout in `mtd.study`); nothing is simulated again.

Attempt i of every collection run starts from the same condition (same seed, same look), so the
five attempts of a situation differ only in who moved the hand and when.

Score: the monitor scored the policy only until the expert took over. The lane in which the
policy moved the hand longest is scored again from its recorded pictures and hand numbers (a
`Scorer`), so the chart can show the score past the takeover. The recorded values are kept, and
the computed ones must agree with them on every step both cover.

Sprite sheet: one tile per shown step, `SHEET_COLUMNS` tiles per row, filled row by row. A tile
holds the fixed camera on the left and the wrist camera on the right.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from mtd.collect import ALL_METHODS
from mtd.contract import CAMERAS, CONTROL_HZ, IMAGE_SIZE
from mtd.dataset import ACTOR_EXPERT, AttemptInfo, DatasetReader, first_expert_step
from mtd.looks import FAMILIES
from mtd.monitor import RNDMonitor
from mtd.policy.runner import BatchedPolicyRunner
from mtd.rollout import recorded_features
from mtd.seeds import TRAINING
from mtd.study import FIRST_POLICY, NO_NEW_DATA, collected_name, monitor_path, policy_dir

FIXED_CAMERA, WRIST_CAMERA = 0, 1
TILE_WIDTH = len(CAMERAS) * IMAGE_SIZE
TILE_HEIGHT = IMAGE_SIZE
SHEET_COLUMNS = 20
SCORE_DIGITS = 5  # significant digits kept of each monitor score
STUDY_FILE = "study.json"
# The policy whose method holds the monitor score of a situation, and the one whose score must
# agree with it up to its own takeover: both run the same score network.
SCORE_METHOD = "failure_monitor"
SCORE_CHECK_METHOD = "novelty_monitor"
# Largest relative difference allowed between a recorded score and the same step scored again.
SCORE_TOLERANCE = 1e-3
# Lanes in which the policy may move the hand without a monitor-chosen restart replacing it.
POLICY_LANES = ("novelty_monitor", "failure_monitor", "random_time", "failure_restart")
# The collection methods whose monitor fired at their threshold, by threshold kind.
THRESHOLD_OF_METHOD = {
    "novelty_monitor": "novelty",
    "failure_monitor": "failure",
    "failure_restart": "failure",
}


# Monitor scores of the steps of one recorded attempt, from its images (T, cameras, H, W, 3) and
# proprio (T, PROPRIO_DIM).
Scorer = Callable[[np.ndarray, np.ndarray], np.ndarray]


def first_policy_scorer(study_seed: int) -> Scorer:
    """Scores recorded steps the way the failure monitor scored them live, on the CPU."""
    torch.set_num_threads(1)  # one thread: float sums in the same order on every machine
    checkpoint = policy_dir(study_seed, FIRST_POLICY) / "policy.pt"
    runner = BatchedPolicyRunner(checkpoint, num_envs=1, device="cpu")
    monitor = RNDMonitor.load(monitor_path(study_seed, "failure"), device="cpu")

    def score(images: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        return monitor.score(recorded_features(runner, images, proprio))

    return score


@dataclass(frozen=True)
class Labels:
    """How the page names and colours things: per policy key and per look family."""

    names: Mapping[str, str]
    colors: Mapping[str, str]
    looks: Mapping[str, str]


def frame_steps(length: int, every: int) -> list[int]:
    """The steps shown as frames: every `every`-th step, and always the last step."""
    if length < 1 or every < 1:
        raise ValueError(f"need a positive length and stride, got {length} and {every}")
    steps = list(range(0, length, every))
    if steps[-1] != length - 1:
        steps.append(length - 1)
    return steps


def sprite_sheet(
    images: np.ndarray, steps: Sequence[int], columns: int = SHEET_COLUMNS
) -> np.ndarray:
    """One tile per step of `steps`, row by row; each tile is the fixed camera beside the wrist
    camera. `images` is (T, cameras, H, W, 3) uint8; unused tiles of the last row stay black."""
    rows = -(-len(steps) // columns)
    sheet = np.zeros((rows * TILE_HEIGHT, columns * TILE_WIDTH, 3), np.uint8)
    for index, step in enumerate(steps):
        top = (index // columns) * TILE_HEIGHT
        left = (index % columns) * TILE_WIDTH
        tile = sheet[top : top + TILE_HEIGHT, left : left + TILE_WIDTH]
        tile[:, :IMAGE_SIZE] = images[step, FIXED_CAMERA]
        tile[:, IMAGE_SIZE:] = images[step, WRIST_CAMERA]
    return sheet


def write_webp(sheet: np.ndarray, path: Path, quality: int) -> None:
    """Lossy WebP at `quality`, with the slowest (smallest) encoder setting; same input, same
    bytes."""
    Image.fromarray(sheet).save(path, "WEBP", quality=quality, method=6)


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


def policy_steps(lane: Mapping[str, Any]) -> int:
    """Number of leading steps in which the policy moved the hand in one exported lane."""
    if lane["takeover_step"] is not None:
        return lane["takeover_step"]
    return lane["steps"]


def longest_policy_lane(lanes: Mapping[str, Mapping[str, Any]]) -> str:
    """The method whose attempt of a situation has the longest stretch moved by the policy.

    A failure_restart attempt counts only when its monitor did not fire: otherwise it holds the
    expert's rerun. Ties go to the first method of `POLICY_LANES`.
    """
    candidates = [
        method
        for method in POLICY_LANES
        if method != "failure_restart" or lanes[method]["fired_step"] is None
    ]
    return max(candidates, key=lambda method: policy_steps(lanes[method]))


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


def significant(values: np.ndarray, digits: int = SCORE_DIGITS) -> list[float]:
    """Plain floats rounded to `digits` significant digits."""
    return [float(f"{value:.{digits}g}") for value in values]


def checked_takeover(actor: np.ndarray, stored: int) -> int | None:
    """The first expert step derived from the actor column, None if the expert never acted.

    Raises ValueError if the stored `takeover_step` attribute (-1 for never) disagrees.
    """
    derived = first_expert_step(actor)
    if derived != stored:
        raise ValueError(f"takeover_step attribute {stored} != first expert step {derived}")
    return None if derived < 0 else derived


def budget_segments(attempts: Sequence[Mapping[str, Any]], budget: int) -> list[list]:
    """`[condition index, family, expert steps]` per attempt that recorded expert steps, in
    collection order. Raises ValueError unless they add up to `budget`."""
    segments = [
        [index, attempt["family"], attempt["expert_steps"]]
        for index, attempt in enumerate(attempts)
        if attempt["expert_steps"] > 0
    ]
    total = sum(steps for *_, steps in segments)
    if total != budget:
        raise ValueError(f"expert steps add up to {total}, not the budget {budget}")
    return segments


def check_same_start(starts: Mapping[str, tuple[int, dict]]) -> None:
    """Raises ValueError unless every method's attempt has the same `(seed, look)`."""
    if len({json.dumps(start, sort_keys=True) for start in starts.values()}) > 1:
        seeds = {method: seed for method, (seed, _) in starts.items()}
        raise ValueError(f"the attempts of one situation start differently: seeds {seeds}")


def outcomes_in_look(conditions: Sequence[Mapping[str, Any]], family: str) -> list[int]:
    """1 per passed, 0 per failed test attempt in look `family`, in file order."""
    return [int(c["success"]) for c in conditions if c["family"] == family]


def unfamiliar_passed(conditions: Sequence[Mapping[str, Any]]) -> int:
    """Number of passed test attempts outside the training look."""
    return sum(bool(c["success"]) for c in conditions if c["family"] != TRAINING)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _policy_files(run: Path, name: str) -> tuple[dict, dict]:
    """A trained policy's train.json and eval_test_full.json, checked to belong together."""
    folder = run / "policies" / name
    train = _read_json(folder / "train.json")
    evaluation = _read_json(folder / "eval_test_full.json")
    if evaluation["policy_version"] != train["policy_version"]:
        raise ValueError(f"{name}: evaluation of another policy version")
    return train, evaluation


def _method_entry(
    method: str,
    summary: dict,
    thresholds: dict,
    train: dict,
    evaluation: dict,
    budget: int,
    labels: Labels,
) -> dict:
    """What the page shows about one collection method and the policy trained on its data."""
    entry: dict[str, Any] = {
        "key": method,
        "name": labels.names[method],
        "color": labels.colors[method],
        "dataset_version": summary["dataset_version"],
    }
    if "policy_version" in summary:
        entry["collecting_policy_version"] = summary["policy_version"]
    if method in THRESHOLD_OF_METHOD:
        stored = thresholds["thresholds"][THRESHOLD_OF_METHOD[method]]
        if summary["threshold"] != stored["threshold"]:
            raise ValueError(f"{method}: threshold differs from the first policy's thresholds")
        entry["monitor_version"] = summary["monitor_version"]
        entry["threshold"] = summary["threshold"]
    if summary["dataset_version"] not in train["dataset_versions"]:
        raise ValueError(f"{method}: the trained policy did not learn from this dataset")
    entry["trained_policy"] = {
        "name": collected_name(method, budget),
        "version": train["policy_version"],
    }
    entry["unfamiliar_passed"] = unfamiliar_passed(evaluation["conditions"])
    entry["segments"] = budget_segments(summary["attempts"], budget)
    return entry


def _lane(
    method: str, reader: DatasetReader, listed: dict, condition: int, every: int, sheet: str
) -> tuple[dict, np.ndarray, AttemptInfo]:
    """One method's attempt of one situation: the page's lane, its sprite sheet and its info."""
    name = reader.attempt_names()[condition]
    info = reader.info(name)
    actor = reader.array(name, "actor")
    if info.seed != listed["seed"]:
        raise ValueError(f"{method} attempt {condition}: seed differs between files")
    expert_steps = int((actor == ACTOR_EXPERT).sum())
    if expert_steps != listed["expert_steps"]:
        raise ValueError(f"{method} attempt {condition}: expert step count differs between files")
    steps = frame_steps(len(actor), every)
    lane: dict[str, Any] = {
        "steps": len(actor),
        "takeover_step": checked_takeover(actor, info.takeover_step),
    }
    if method == "failure_restart":
        lane["fired_step"] = None if info.fired_step < 0 else info.fired_step
    lane |= {
        "success": info.success,
        "expert_steps": expert_steps,
        "sheet": sheet,
        "frames": len(steps),
    }
    return lane, sprite_sheet(reader.array(name, "images"), steps), info


def _situation_score(
    condition: int,
    readers: Mapping[str, DatasetReader],
    lanes: Mapping[str, Mapping[str, Any]],
    recorded: Mapping[str, np.ndarray],
    scorer: Scorer,
) -> tuple[np.ndarray, float]:
    """The policy's score over its longest stretch in one situation, and the largest relative
    difference from the recorded scores.

    Both monitor methods recorded the same score network's values, so the novelty method's must
    be the start of the failure method's.
    """
    score, check = recorded[SCORE_METHOD], recorded[SCORE_CHECK_METHOD]
    if len(check) > len(score) or not np.array_equal(check, score[: len(check)]):
        raise ValueError(f"condition {condition}: the two monitors scored differently")
    source = longest_policy_lane(lanes)
    moved = policy_steps(lanes[source])
    name = readers[source].attempt_names()[condition]
    images = readers[source].array(name, "images")[:moved]
    computed = scorer(images, readers[source].array(name, "proprio")[:moved])
    return joined_score(score, computed)


def export(
    run: Path,
    out: Path,
    *,
    study_seed: int,
    study_seed_count: int,
    budget: int,
    conditions: Sequence[int],
    every: int,
    quality: int,
    labels: Labels,
    scorer: Scorer,
) -> tuple[dict, float]:
    """Write `STUDY_FILE` and the sprite sheets of `conditions` to `out`.

    Returns the JSON data and the largest relative difference between a recorded score and the
    same step scored again by `scorer`.

    `run` is one study seed's run folder. Sheets of an earlier export are removed first, so `out`
    holds exactly what the JSON names. Paths in the JSON are relative to the viewer folder, the
    parent of `out`.
    """
    thresholds = _read_json(run / "policies" / FIRST_POLICY / "thresholds.json")
    policies = {
        NO_NEW_DATA: _policy_files(run, NO_NEW_DATA),
        **{m: _policy_files(run, collected_name(m, budget)) for m in ALL_METHODS},
    }
    test_order = {key: [c["seed"] for c in ev["conditions"]] for key, (_, ev) in policies.items()}
    if len({json.dumps(order) for order in test_order.values()}) > 1:
        raise ValueError("the policies were tested on different condition lists")

    stems = {m: run / "collect" / collected_name(m, budget) for m in ALL_METHODS}
    summaries = {m: _read_json(stem.with_suffix(".json")) for m, stem in stems.items()}
    methods = [
        _method_entry(m, summaries[m], thresholds, *policies[m], budget, labels)
        for m in ALL_METHODS
    ]

    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.webp"):
        stale.unlink()
    readers = {m: DatasetReader(stem.with_suffix(".hdf5")) for m, stem in stems.items()}
    try:
        for method, reader in readers.items():
            if reader.version_id != summaries[method]["dataset_version"]:
                raise ValueError(f"{method}: data file and summary name different versions")
            if len(reader.attempt_names()) != len(summaries[method]["attempts"]):
                raise ValueError(f"{method}: data file and summary list different attempts")
        situations = []
        largest_difference = 0.0
        for condition in conditions:
            lanes, starts, scores = {}, {}, {}
            for method, reader in readers.items():
                sheet_name = f"c{condition:02d}_{method}.webp"
                listed = summaries[method]["attempts"][condition]
                lane, sheet, info = _lane(
                    method, reader, listed, condition, every, f"{out.name}/{sheet_name}"
                )
                write_webp(sheet, out / sheet_name, quality)
                lanes[method] = lane
                starts[method] = (info.seed, info.look)
                name = reader.attempt_names()[condition]
                scores[method] = score_prefix(reader.array(name, "monitor_score"))
            check_same_start(starts)
            recorded = scores[SCORE_METHOD]
            full_score, difference = _situation_score(condition, readers, lanes, scores, scorer)
            largest_difference = max(largest_difference, difference)
            family = summaries[SCORE_METHOD]["attempts"][condition]["family"]
            situations.append(
                {
                    "condition": condition,
                    "seed": starts[SCORE_METHOD][0],
                    "family": family,
                    "score": significant(full_score),
                    "score_recorded": len(recorded),
                    "lanes": lanes,
                    "tests": {
                        key: outcomes_in_look(ev["conditions"], family)
                        for key, (_, ev) in policies.items()
                    },
                }
            )
    finally:
        for reader in readers.values():
            reader.close()

    reference_train, reference_eval = policies[NO_NEW_DATA]
    study = {
        "study_seed": study_seed,
        "study_seed_count": study_seed_count,
        "budget": budget,
        "seconds_per_step": 1 / CONTROL_HZ,
        "frame_stride": every,
        "tile": {"width": TILE_WIDTH, "height": TILE_HEIGHT},
        "sheet_columns": SHEET_COLUMNS,
        "monitor": {
            "novelty_threshold": thresholds["thresholds"]["novelty"]["threshold"],
            "failure_threshold": thresholds["thresholds"]["failure"]["threshold"],
            "consecutive": thresholds["consecutive"],
            "opening_steps": thresholds["opening_steps"],
        },
        "looks": [{"key": f, "name": labels.looks[f]} for f in (TRAINING, *FAMILIES)],
        "reference": {
            "key": NO_NEW_DATA,
            "name": labels.names[NO_NEW_DATA],
            "color": labels.colors[NO_NEW_DATA],
            "version": reference_train["policy_version"],
            "unfamiliar_passed": unfamiliar_passed(reference_eval["conditions"]),
        },
        "unfamiliar_test_attempts": sum(
            c["family"] != TRAINING for c in reference_eval["conditions"]
        ),
        "methods": methods,
        "situations": situations,
    }
    text = json.dumps(study, separators=(",", ":"), ensure_ascii=False)
    (out / STUDY_FILE).write_text(text + "\n", encoding="utf-8", newline="\n")
    return study, largest_difference
