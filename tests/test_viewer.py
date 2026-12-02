"""The viewer export: sheet layout, score prefixes and their continuation, takeover checks,
budget segments, and a full export from a small synthetic run folder."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from PIL import Image

from mtd.collect import ALL_METHODS
from mtd.contract import ACTION_DIM, CAMERAS, IMAGE_SIZE, PROPRIO_DIM
from mtd.dataset import Attempt, AttemptInfo, DatasetWriter
from mtd.study import FIRST_POLICY, NO_NEW_DATA, collected_name
from mtd.viewer import (
    SHEET_COLUMNS,
    STUDY_FILE,
    TILE_HEIGHT,
    TILE_WIDTH,
    Labels,
    budget_segments,
    check_same_start,
    checked_takeover,
    export,
    frame_steps,
    joined_score,
    longest_policy_lane,
    score_prefix,
    sprite_sheet,
)

BUDGET = 12
SEEDS = (100, 101)
FAMILIES = ("training", "surfaces")
NOVELTY, FAILURE = 0.004, 0.008
# Per method, per condition: (attempt length, takeover step, fired step). Every method's expert
# steps add up to BUDGET.
PLAN = {
    "whole": [(5, 0, -1), (7, 0, -1)],
    "novelty_monitor": [(6, -1, -1), (14, 2, -1)],
    "failure_monitor": [(6, -1, -1), (16, 4, -1)],
    "random_time": [(15, 3, -1), (9, -1, -1)],
    "failure_restart": [(6, -1, -1), (12, 0, 4)],
}
MONITORED = {"novelty_monitor": NOVELTY, "failure_monitor": FAILURE, "failure_restart": FAILURE}
LABELS = Labels(
    names={key: key.replace("_", " ").capitalize() for key in (NO_NEW_DATA, *ALL_METHODS)},
    colors={key: "#000000" for key in (NO_NEW_DATA, *ALL_METHODS)},
    looks={
        family: family
        for family in ("training", "lighting", "surfaces", "camera", "sensor", "mixed")
    },
)
# Test list shared by every policy: two training-look attempts, one in each of two other looks.
TEST_FAMILIES = ("training", "training", "surfaces", "lighting")


def policy_score(length: int) -> np.ndarray:
    """The policy's monitor score in a synthetic attempt: rising by 0.001 per step."""
    return (np.arange(length, dtype=np.float32) + 1) / 1000


def stub_scorer(images: np.ndarray, proprio: np.ndarray) -> np.ndarray:
    """Scores each step as the policy's score of `policy_score`, read from the step number that
    the synthetic fixed-camera picture is filled with."""
    return (images[:, 0, 0, 0, 0].astype(np.float64) + 1) / 1000


def synthetic_attempt(method: str, condition: int, length: int, takeover: int, fired: int):
    actor = np.zeros(length, np.uint8)
    if takeover >= 0:
        actor[takeover:] = 1
    # The monitor scored the policy's steps, including the one it fired at; never the expert's.
    score = np.full(length, np.nan, np.float32)
    if method in MONITORED and takeover != 0:
        scored = length if takeover < 0 else takeover + 1
        score[:scored] = policy_score(scored)
    steps = np.arange(length, dtype=np.uint8)
    images = np.zeros((length, len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
    images[:, 0] = steps[:, None, None, None]
    images[:, 1] = 128 + steps[:, None, None, None]
    return Attempt(
        info=AttemptInfo(
            seed=SEEDS[condition],
            look={"condition": condition},
            method=method,
            policy_version="" if method == "whole" else "p-first",
            monitor_version="m-1" if method in MONITORED else "",
            threshold=MONITORED.get(method, math.nan),
            takeover_step=takeover,
            success=condition == 0,
            task="PickPlaceCan",
            fired_step=fired,
        ),
        images=images,
        proprio=np.zeros((length, PROPRIO_DIM), np.float32),
        actions=np.zeros((length, ACTION_DIM), np.float32),
        actor=actor,
        monitor_score=score,
    )


def write_json(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def make_run(root, plan=PLAN):
    """A run folder in the study's layout with two conditions collected by every method."""
    run = root / "run"
    write_json(
        run / "policies" / FIRST_POLICY / "thresholds.json",
        {
            "consecutive": 3,
            "opening_steps": 2,
            "thresholds": {
                "novelty": {"threshold": NOVELTY, "monitor_version": "m-1"},
                "failure": {"threshold": FAILURE, "monitor_version": "m-1"},
            },
        },
    )
    tests = [{"seed": i, "family": f, "success": i % 2 == 0} for i, f in enumerate(TEST_FAMILIES)]
    for key in (NO_NEW_DATA, *ALL_METHODS):
        name = key if key == NO_NEW_DATA else collected_name(key, BUDGET)
        versions = ["base"] if key == NO_NEW_DATA else ["base", f"{name}-v"]
        write_json(
            run / "policies" / name / "train.json",
            {"dataset_versions": versions, "policy_version": f"{name}-p"},
        )
        write_json(
            run / "policies" / name / "eval_test_full.json",
            {"policy_version": f"{name}-p", "conditions": tests},
        )
    (run / "collect").mkdir()
    for method, attempts in plan.items():
        stem = run / "collect" / collected_name(method, BUDGET)
        with DatasetWriter(stem.with_suffix(".hdf5"), f"{stem.name}-v", {}) as writer:
            for condition, spec in enumerate(attempts):
                writer.add(synthetic_attempt(method, condition, *spec))
        summary = {"method": method, "budget": BUDGET, "dataset_version": f"{stem.name}-v"}
        if method != "whole":
            summary["policy_version"] = "p-first"
        if method in MONITORED:
            summary |= {"monitor_version": "m-1", "threshold": MONITORED[method]}
        summary["attempts"] = [
            {
                "seed": SEEDS[condition],
                "family": FAMILIES[condition],
                "takeover_step": takeover,
                "expert_steps": 0 if takeover < 0 else length - takeover,
            }
            for condition, (length, takeover, _) in enumerate(attempts)
        ]
        write_json(stem.with_suffix(".json"), summary)
    return run


def run_export(run, out, scorer=stub_scorer):
    study, _ = export(
        run,
        out,
        study_seed=1,
        study_seed_count=5,
        budget=BUDGET,
        conditions=[1, 0],
        every=2,
        quality=60,
        labels=LABELS,
        scorer=scorer,
    )
    return study


def test_frame_steps_take_every_nth_step_and_the_last():
    assert frame_steps(7, 2) == [0, 2, 4, 6]
    assert frame_steps(8, 2) == [0, 2, 4, 6, 7]
    assert frame_steps(1, 3) == [0]
    with pytest.raises(ValueError):
        frame_steps(0, 2)


def test_sprite_sheet_puts_cameras_side_by_side_row_by_row():
    length = 45
    steps = np.arange(length, dtype=np.uint8)
    images = np.zeros((length, len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
    images[:, 0] = steps[:, None, None, None]
    images[:, 1] = 100 + steps[:, None, None, None]
    shown = frame_steps(length, 2)  # 0, 2, ..., 44: 23 frames, two rows
    sheet = sprite_sheet(images, shown)
    assert sheet.shape == (2 * TILE_HEIGHT, SHEET_COLUMNS * TILE_WIDTH, 3)
    for index, step in enumerate(shown):
        top = (index // SHEET_COLUMNS) * TILE_HEIGHT
        left = (index % SHEET_COLUMNS) * TILE_WIDTH
        tile = sheet[top : top + TILE_HEIGHT, left : left + TILE_WIDTH]
        assert (tile[:, :IMAGE_SIZE] == step).all()  # fixed camera on the left
        assert (tile[:, IMAGE_SIZE:] == 100 + step).all()  # wrist camera on the right
    assert shown[-1] == length - 1
    assert (sheet[TILE_HEIGHT:, 3 * TILE_WIDTH :] == 0).all()  # unused tiles of the last row


def test_score_prefix_stops_at_the_first_missing_step():
    nan = np.nan
    np.testing.assert_array_equal(score_prefix(np.array([1.0, 2.0, nan, nan])), [1.0, 2.0])
    np.testing.assert_array_equal(score_prefix(np.array([1.0, 2.0])), [1.0, 2.0])
    assert score_prefix(np.array([nan, nan])).size == 0
    with pytest.raises(ValueError, match="resumes"):
        score_prefix(np.array([1.0, nan, 2.0]))


def test_takeover_is_derived_from_the_actor_column_and_checked():
    assert checked_takeover(np.array([0, 0, 1, 1], np.uint8), 2) == 2
    assert checked_takeover(np.array([1, 1], np.uint8), 0) == 0
    assert checked_takeover(np.array([0, 0], np.uint8), -1) is None
    with pytest.raises(ValueError, match="takeover_step attribute 3"):
        checked_takeover(np.array([0, 0, 1, 1], np.uint8), 3)


def test_budget_segments_list_recording_attempts_and_add_up_to_the_budget():
    attempts = [
        {"family": "training", "expert_steps": 0},
        {"family": "surfaces", "expert_steps": 5},
        {"family": "mixed", "expert_steps": 7},
    ]
    assert budget_segments(attempts, 12) == [[1, "surfaces", 5], [2, "mixed", 7]]
    with pytest.raises(ValueError, match="add up to 12, not the budget 13"):
        budget_segments(attempts, 13)


def test_same_start_is_required_of_every_method():
    check_same_start({"whole": (1, {"a": 1}), "random_time": (1, {"a": 1})})
    with pytest.raises(ValueError, match="start differently"):
        check_same_start({"whole": (1, {"a": 1}), "random_time": (2, {"a": 1})})
    with pytest.raises(ValueError, match="start differently"):
        check_same_start({"whole": (1, {"a": 1}), "random_time": (1, {"a": 2})})


def test_export_writes_what_the_page_needs(tmp_path):
    out = tmp_path / "viewer" / "data"
    study = run_export(make_run(tmp_path), out)
    assert json.loads((out / STUDY_FILE).read_text()) == study
    assert str(tmp_path) not in (out / STUDY_FILE).read_text()
    assert [m["key"] for m in study["methods"]] == list(ALL_METHODS)
    assert all(sum(s[2] for s in m["segments"]) == BUDGET for m in study["methods"])
    assert "collecting_policy_version" not in study["methods"][0]
    assert study["methods"][2]["threshold"] == FAILURE
    assert study["methods"][2]["trained_policy"]["name"] == collected_name("failure_monitor", 12)
    assert study["unfamiliar_test_attempts"] == 2

    situation = study["situations"][0]
    assert (situation["condition"], situation["seed"], situation["family"]) == (1, 101, "surfaces")
    # Recorded until the failure monitor fired at step 4, then scored again over the random-time
    # attempt, in which the policy moved the hand for all 9 steps.
    assert situation["score_recorded"] == 5
    assert situation["score"] == pytest.approx(policy_score(9).tolist(), rel=1e-5)
    assert situation["tests"][NO_NEW_DATA] == [1]  # the one surfaces test attempt, passed
    lanes = situation["lanes"]
    assert lanes["failure_monitor"]["takeover_step"] == 4
    assert lanes["failure_restart"]["fired_step"] == 4
    assert "fired_step" not in lanes["failure_monitor"]
    assert study["situations"][1]["lanes"]["failure_monitor"]["takeover_step"] is None
    assert study["situations"][1]["tests"][NO_NEW_DATA] == [1, 0]

    whole = lanes["whole"]
    assert whole["sheet"] == "data/c01_whole.webp"
    assert whole["frames"] == len(frame_steps(7, 2))
    with Image.open(out / "c01_whole.webp") as sheet:
        assert sheet.size == (SHEET_COLUMNS * TILE_WIDTH, TILE_HEIGHT)


def test_longest_policy_lane_skips_expert_reruns():
    lanes = {
        "novelty_monitor": {"steps": 30, "takeover_step": 18},
        "failure_monitor": {"steps": 60, "takeover_step": 40},
        "random_time": {"steps": 50, "takeover_step": 33},
        "failure_restart": {"steps": 45, "takeover_step": 0, "fired_step": 40},
    }
    assert longest_policy_lane(lanes) == "failure_monitor"
    lanes["random_time"] = {"steps": 80, "takeover_step": None}
    assert longest_policy_lane(lanes) == "random_time"
    lanes["failure_restart"] = {"steps": 90, "takeover_step": None, "fired_step": None}
    assert longest_policy_lane(lanes) == "failure_restart"


def test_joined_score_keeps_recorded_values_and_checks_the_overlap():
    recorded = np.array([1.0, 2.0, 3.0], np.float32)
    series, difference = joined_score(recorded, np.array([1.0, 2.0002, 3.0, 4.0, 5.0]))
    np.testing.assert_array_equal(series, [1.0, 2.0, 3.0, 4.0, 5.0])  # recorded 2.0 kept
    assert difference == pytest.approx(1e-4)
    series, _ = joined_score(recorded, np.array([1.0, 2.0]))  # nothing past the recording
    np.testing.assert_array_equal(series, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="differs from the recorded one"):
        joined_score(recorded, np.array([1.0, 2.01, 3.0, 4.0]))


def test_export_rejects_a_score_that_does_not_match_the_recording(tmp_path):
    def shifted(images, proprio):
        return stub_scorer(images, proprio) * 1.01

    with pytest.raises(ValueError, match="differs from the recorded one"):
        run_export(make_run(tmp_path), tmp_path / "viewer" / "data", shifted)


def test_export_is_byte_identical_when_repeated(tmp_path):
    run = make_run(tmp_path)
    first, second = tmp_path / "a" / "data", tmp_path / "b" / "data"
    run_export(run, first)
    run_export(run, second)
    names = sorted(p.name for p in first.iterdir())
    assert names == sorted(p.name for p in second.iterdir())
    assert all((first / n).read_bytes() == (second / n).read_bytes() for n in names)


def test_export_rejects_attempts_that_start_differently(tmp_path):
    run = make_run(tmp_path)
    # Rewrite whole's second attempt from the first condition's seed and look.
    stem = run / "collect" / collected_name("whole", BUDGET)
    stem.with_suffix(".hdf5").unlink()
    with DatasetWriter(stem.with_suffix(".hdf5"), f"{stem.name}-v", {}) as writer:
        writer.add(synthetic_attempt("whole", 0, 5, 0, -1))
        writer.add(synthetic_attempt("whole", 0, 7, 0, -1))
    summary = json.loads(stem.with_suffix(".json").read_text())
    summary["attempts"][1]["seed"] = SEEDS[0]
    write_json(stem.with_suffix(".json"), summary)
    with pytest.raises(ValueError, match="start differently"):
        run_export(run, tmp_path / "viewer" / "data")
