"""The study video's frames: the frame schedule, the score scale, the actor bar and its end cap
at their pixels, and the result card's numbers read from synthetic test results."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import ImageColor

from mtd.contract import CAMERAS, IMAGE_SIZE
from mtd.video import (
    BAR,
    CAP_GAP,
    FOOTNOTE_FONT,
    FPS,
    HEIGHT,
    HOLD_SECONDS,
    INK,
    MARGIN,
    PLOT_RIGHT,
    POLICY_GREY,
    SENTENCE_FONT,
    SURFACE,
    WIDTH,
    AttemptPanel,
    CardRow,
    ScoreScale,
    attempt_frame,
    card_frame,
    card_sentences,
    font,
    frame_states,
    log_range,
    points_difference,
    step_x,
    unfamiliar_results,
    visible_rows,
    wrap,
)

EXPERT = "#1baf7a"
THRESHOLD = 0.01
SCALE = ScoreScale(-4, -1, THRESHOLD, EXPERT)
VIEW = np.zeros((480, 480, 3), np.uint8)
PICTURES = np.zeros((len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
HOLD_FRAMES = round(HOLD_SECONDS * FPS)


def rgb(color: str) -> tuple[int, int, int]:
    return ImageColor.getrgb(color)


def panel(success: bool = True, takeover: int = 5, length: int = 10) -> AttemptPanel:
    actor = np.zeros(length, np.uint8)
    actor[takeover:] = 1
    return AttemptPanel(
        caption="caption",
        subcaption="second line",
        actor=actor,
        success=success,
        expert_color=EXPERT,
        score=np.full(takeover + 1, 0.001),
        score_color=INK,
        speed=1.5,
        fired_step=takeover,
        fired_color=EXPERT,
    )


def pixel(frame: np.ndarray, x: float, y: float) -> tuple[int, int, int]:
    return tuple(int(v) for v in frame[round(y), round(x)])


BAR_MIDDLE = (BAR.top + BAR.bottom - 1) / 2


def test_frame_states_play_each_step_at_the_speed_then_hold_the_end():
    # 1.5x at 30 frames per second and 20 steps per second: one step per frame.
    assert frame_states(10, 1.5) == list(range(10)) + [10] * HOLD_FRAMES
    # 4x: 8/3 steps per frame, rounded down, the end state never shown before the hold.
    assert frame_states(10, 4) == [0, 2, 5, 8] + [10] * HOLD_FRAMES
    # A 400-step attempt at 4x lasts 400 / 80 seconds plus the hold.
    assert len(frame_states(400, 4)) / FPS == pytest.approx(5.0 + HOLD_SECONDS)
    with pytest.raises(ValueError):
        frame_states(0, 1.5)


def test_log_range_covers_every_value_with_whole_powers_of_ten():
    assert log_range([0.003, 0.02, np.nan]) == (-3, -1)
    assert log_range([0.001]) == (-3, -3)
    with pytest.raises(ValueError):
        log_range([0.0, 1.0])
    assert SCALE.y(1e-4) == pytest.approx(548) and SCALE.y(1e-1) == pytest.approx(404)


def test_bar_shows_who_moved_the_hand_up_to_the_current_state():
    shown = panel()
    frame = attempt_frame(shown, SCALE, 7, VIEW, PICTURES)
    assert frame.shape == (HEIGHT, WIDTH, 3) and frame.dtype == np.uint8
    for step, color in ((2, POLICY_GREY), (6, EXPERT), (8, SURFACE)):  # step 8 not yet moved
        assert pixel(frame, step_x(step + 0.5, shown.length), BAR.top + 2) == rgb(color)
    assert pixel(frame, step_x(5, shown.length), BAR_MIDDLE) == rgb(EXPERT)  # takeover dot
    # The firing dot sits on the chart in the same column as the takeover dot.
    assert pixel(frame, step_x(5, shown.length), SCALE.y(0.001)) == rgb(EXPERT)


def test_end_cap_shows_the_outcome_only_at_the_end():
    inside = (PLOT_RIGHT + CAP_GAP + 3, BAR_MIDDLE)
    centre = (PLOT_RIGHT + CAP_GAP + BAR.height / 2, BAR_MIDDLE)
    before_end = attempt_frame(panel(), SCALE, 9, VIEW, PICTURES)
    assert pixel(before_end, *centre) == rgb(SURFACE)
    passed = attempt_frame(panel(success=True), SCALE, 10, VIEW, PICTURES)
    assert pixel(passed, *inside) == rgb(INK)  # filled square
    failed = attempt_frame(panel(success=False), SCALE, 10, VIEW, PICTURES)
    assert pixel(failed, *inside) == rgb(SURFACE)  # hollow square
    assert pixel(failed, *centre) == rgb(INK)  # with a cross


def test_points_are_percentage_points_of_the_test_attempts():
    assert points_difference([130, 130], [129, 128], 200) == pytest.approx(0.75)
    assert points_difference([10], [12], 50) == pytest.approx(-4.0)


def test_rows_appear_one_by_one_over_the_reveal_time():
    shown = [visible_rows(frame, 6) for frame in range(3 * FPS)]
    assert shown[0] == 1
    assert shown[FPS // 3 - 1] == 1 and shown[FPS // 3] == 2  # every third of a second
    assert shown[2 * FPS - 1] == 6 and shown[-1] == 6


def test_card_rejects_counts_outside_its_axis():
    row = CardRow(name="Whole attempts", tag="", color=EXPERT, passed=(120, 160))
    with pytest.raises(ValueError, match="outside"):
        card_frame("heading", [row], 1, [], "", show_text=False)


def test_wrap_keeps_lines_within_the_width():
    typeface = font(*FOOTNOTE_FONT)
    lines = wrap("one two three four five six seven", typeface, 120)
    assert len(lines) > 1 and " ".join(lines) == "one two three four five six seven"
    assert all(typeface.getlength(line) <= 120 for line in lines)


def test_unfamiliar_results_count_passes_outside_the_training_look(tmp_path):
    def write(seed, name, outcomes):
        conditions = [{"family": family, "success": success} for family, success in outcomes]
        path = tmp_path / str(seed) / "policies" / name / "eval_test_full.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"conditions": conditions}))

    for seed, extra in ((1, True), (2, False)):
        write(seed, "a", [("training", True), ("surfaces", True), ("camera", extra)])
        write(seed, "b", [("training", True), ("surfaces", False), ("camera", False)])
    passed, attempts = unfamiliar_results(tmp_path, [1, 2], ["a", "b"])
    assert passed == {"a": (2, 1), "b": (0, 0)} and attempts == 2
    assert points_difference(passed["a"], passed["b"], attempts) == pytest.approx(75.0)

    write(3, "a", [("surfaces", True)])
    write(3, "b", [("surfaces", True), ("camera", True)])
    with pytest.raises(ValueError, match="different numbers"):
        unfamiliar_results(tmp_path, [3], ["a", "b"])


def test_card_sentences_use_the_chart_unit_and_fit_the_frame():
    whole, failure_monitor, failure_restart = (129, 131), (130, 130), (138, 139)
    lines = card_sentences(failure_monitor, failure_restart, whole, 200)
    assert lines == [
        "Method 1 matched whole expert attempts: 130.0 against 130.0 of 200.",
        "Method 2 passed 8.5 more of 200 than whole expert attempts (4.2 percentage points).",
    ]
    typeface = font(*SENTENCE_FONT)
    assert all(typeface.getlength(line) <= WIDTH - 2 * MARGIN for line in lines)
    with pytest.raises(ValueError, match="not more than whole"):
        card_sentences(failure_monitor, whole, whole, 200)
