"""Frames of the study video: recorded attempts beside the monitor's score, then the result.

An attempt segment shows one attempt state by state (state t: the scene before movement t;
state T: the scene after the last one, see `mtd.replay`). Each frame holds a large simulator
view, the two pictures the policy received, the monitor's score so far and a bar of who moved
the hand so far, on one step axis. The result card shows how many unfamiliar test attempts each
policy passed, per study seed.

Everything here takes arrays and returns frames, in the colours of the figures and the attempt
viewer. Fonts are the DejaVu files that ship with matplotlib, so frames do not depend on the
fonts installed.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from mtd.contract import CAMERAS, CONTROL_HZ, IMAGE_SIZE
from mtd.dataset import first_expert_step
from mtd.labels import GRID, INK, SECONDARY_INK, SURFACE
from mtd.records import unfamiliar_count, unfamiliar_passed

WIDTH, HEIGHT = 1280, 720
FPS = 30
HOLD_SECONDS = 0.7  # each attempt rests on its last state this long

POLICY_GREY = "#c9c8c0"


@dataclass(frozen=True)
class Box:
    """A rectangle in frame pixels; `right` and `bottom` are exclusive."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


MARGIN = 48
CAPTION_TOP, SUBCAPTION_TOP = 28, 72
VIEW = Box(MARGIN, 124, MARGIN + 480, 604)
COLUMN_LEFT = 576  # left edge of everything right of the view
PICTURE_SCALE = 2.5
PICTURE_SIZE = round(IMAGE_SIZE * PICTURE_SCALE)
PICTURE_GAP = 12
PICTURES_TOP = VIEW.top
# The score chart and the actor bar share one step axis from `PLOT_LEFT` to `PLOT_RIGHT`.
PLOT_LEFT, PLOT_RIGHT = 640, 1120
CHART = Box(PLOT_LEFT, 404, PLOT_RIGHT, 548)
BAR = Box(PLOT_LEFT, 586, PLOT_RIGHT, 602)
CAP_GAP = 8  # between the bar's end and the end cap
CLOCK_BOTTOM = HEIGHT - 32


@cache
def font(mono: bool, size: int) -> ImageFont.FreeTypeFont:
    """DejaVu Sans, or DejaVu Sans Mono, at `size` pixels."""
    family = "DejaVu Sans Mono" if mono else "DejaVu Sans"
    path = font_manager.findfont(
        font_manager.FontProperties(family=family), fallback_to_default=False
    )
    return ImageFont.truetype(path, size)


CAPTION_FONT = (False, 30)
SUBCAPTION_FONT = (False, 22)
LABEL_FONT = (True, 15)
TICK_FONT = (True, 13)
OUTCOME_FONT = (False, 18)
CARD_ROW_FONT = (False, 20)
SENTENCE_FONT = (False, 24)
FOOTNOTE_FONT = (False, 18)


def frame_states(
    length: int, speed: float, fps: int = FPS, hold_seconds: float = HOLD_SECONDS
) -> list[int]:
    """The state shown in each frame of an attempt of `length` steps played at `speed`.

    The steps run at `CONTROL_HZ` times `speed` per second, from state 0 until just before the
    end, then the end state `length` holds for `hold_seconds`.
    """
    if length < 1 or speed <= 0:
        raise ValueError(f"need a positive length and speed, got {length} and {speed}")
    steps_per_frame = Fraction(speed).limit_denominator(1000) * CONTROL_HZ / fps
    moving = math.ceil(length / steps_per_frame)
    states = [math.floor(frame * steps_per_frame) for frame in range(moving)]
    return states + [length] * round(hold_seconds * fps)


def log_range(values: Iterable[float]) -> tuple[int, int]:
    """The whole powers of ten just below and above the given positive values."""
    finite = np.array([v for v in values if np.isfinite(v)], np.float64)
    if finite.size == 0 or (finite <= 0).any():
        raise ValueError("a log scale needs positive values")
    return math.floor(np.log10(finite.min())), math.ceil(np.log10(finite.max()))


@dataclass(frozen=True)
class ScoreScale:
    """The score chart's fixed y axis and the failure threshold drawn on it."""

    low_exponent: int
    high_exponent: int
    threshold: float
    threshold_color: str

    def y(self, score: float) -> float:
        share = (math.log10(score) - self.low_exponent) / (self.high_exponent - self.low_exponent)
        return CHART.bottom - share * CHART.height


@dataclass(frozen=True)
class AttemptPanel:
    """What one attempt segment shows, besides the views and pictures of each state.

    `score` covers the first len(score) steps, the ones the monitor scored; the chart draws it up
    to the state shown. With `score_still` the whole score is drawn from the first frame: used
    when the score belongs to the policy's run that was put back, not to the run shown.
    `fired_step` marks the step at which the monitor fired on the chart, with a dot in
    `fired_color`; `stopped_step` marks on the bar the step at which the run that was put back
    was stopped.
    """

    caption: str
    subcaption: str
    actor: np.ndarray  # (T,) 0 = policy, 1 = expert
    success: bool
    expert_color: str
    score: np.ndarray
    score_color: str
    speed: float
    score_still: bool = False
    fired_step: int | None = None
    fired_color: str = INK
    stopped_step: int | None = None

    @property
    def length(self) -> int:
        return len(self.actor)


def step_x(step: float, length: int) -> float:
    """Horizontal position of a step on the shared axis of an attempt of `length` steps."""
    return PLOT_LEFT + step * (PLOT_RIGHT - PLOT_LEFT) / length


def blank_frame() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (WIDTH, HEIGHT), SURFACE)
    return image, ImageDraw.Draw(image)


def draw_caption(draw: ImageDraw.ImageDraw, caption: str, subcaption: str) -> None:
    draw.text((MARGIN, CAPTION_TOP), caption, fill=INK, font=font(*CAPTION_FONT))
    if subcaption:
        draw.text(
            (MARGIN, SUBCAPTION_TOP), subcaption, fill=SECONDARY_INK, font=font(*SUBCAPTION_FONT)
        )


def draw_label(draw: ImageDraw.ImageDraw, left: int, top: int, text: str) -> None:
    draw.text((left, top), text, fill=SECONDARY_INK, font=font(*LABEL_FONT))


def draw_view(image: Image.Image, draw: ImageDraw.ImageDraw, view: np.ndarray) -> None:
    """The simulator view, scaled to fill `VIEW` if it was rendered smaller."""
    picture = Image.fromarray(view)
    if picture.size != (VIEW.width, VIEW.height):
        picture = picture.resize((VIEW.width, VIEW.height), Image.Resampling.LANCZOS)
    image.paste(picture, (VIEW.left, VIEW.top))
    draw_label(draw, VIEW.left, VIEW.bottom + 8, "simulator view")


def draw_pictures(image: Image.Image, draw: ImageDraw.ImageDraw, pictures: np.ndarray) -> None:
    """The policy's camera pictures of one state, enlarged without smoothing."""
    for index in range(len(CAMERAS)):
        picture = Image.fromarray(pictures[index]).resize(
            (PICTURE_SIZE, PICTURE_SIZE), Image.Resampling.NEAREST
        )
        image.paste(picture, (COLUMN_LEFT + index * (PICTURE_SIZE + PICTURE_GAP), PICTURES_TOP))
    top = PICTURES_TOP + PICTURE_SIZE + 8
    draw_label(draw, COLUMN_LEFT, top, f"what the policy sees ({IMAGE_SIZE} x {IMAGE_SIZE})")


def superscript(exponent: int) -> str:
    digits = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return str(exponent).translate(digits)


def draw_dot(draw: ImageDraw.ImageDraw, x: float, y: float, radius: int, color: str) -> None:
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius), fill=color, outline=SURFACE, width=2
    )


def draw_score_chart(
    draw: ImageDraw.ImageDraw, panel: AttemptPanel, scale: ScoreScale, state: int
) -> None:
    """Grid at each power of ten, the threshold, the score up to `state`, and the firing dot."""
    draw_label(draw, COLUMN_LEFT, CHART.top - 26, "monitor score")
    ticks = font(*TICK_FONT)
    for exponent in range(scale.low_exponent, scale.high_exponent + 1):
        y = scale.y(10.0**exponent)
        draw.line((PLOT_LEFT, y, PLOT_RIGHT, y), fill=GRID, width=1)
        draw.text(
            (PLOT_LEFT - 8, y),
            f"10{superscript(exponent)}",
            fill=SECONDARY_INK,
            font=ticks,
            anchor="rm",
        )
    threshold_y = scale.y(scale.threshold)
    draw.line(
        (PLOT_LEFT, threshold_y, PLOT_RIGHT, threshold_y), fill=scale.threshold_color, width=2
    )
    draw.text(
        (PLOT_RIGHT + CAP_GAP, threshold_y),
        "threshold",
        fill=scale.threshold_color,
        font=ticks,
        anchor="lm",
    )
    last = len(panel.score) - 1 if panel.score_still else min(state, len(panel.score) - 1)
    points = [(step_x(s, panel.length), scale.y(panel.score[s])) for s in range(last + 1)]
    if len(points) > 1:
        draw.line(points, fill=panel.score_color, width=2, joint="curve")
    if panel.fired_step is not None and last >= panel.fired_step:
        x = step_x(panel.fired_step, panel.length)
        draw_dot(draw, x, scale.y(panel.score[panel.fired_step]), 6, panel.fired_color)


def draw_actor_legend(draw: ImageDraw.ImageDraw, expert_color: str) -> None:
    """Swatches for the policy and the expert, right-aligned above the bar."""
    label = font(*LABEL_FONT)
    top = BAR.top - 26
    right = PLOT_RIGHT
    for text, color in (("expert", expert_color), ("policy", POLICY_GREY)):
        right -= round(draw.textlength(text, font=label))
        draw.text((right, top), text, fill=SECONDARY_INK, font=label)
        right -= 18
        draw.rectangle((right, top + 4, right + 11, top + 15), fill=color)
        right -= 16


def draw_actor_bar(draw: ImageDraw.ImageDraw, panel: AttemptPanel, state: int) -> None:
    """Who moved the hand in each step before `state`, the takeover dot, and at the end the
    outcome: a filled square for passed, a crossed hollow one for failed."""
    draw_label(draw, COLUMN_LEFT, BAR.top - 26, "who moved the hand")
    draw_actor_legend(draw, panel.expert_color)
    draw.rectangle((BAR.left, BAR.top, BAR.right - 1, BAR.bottom - 1), outline=GRID)
    for step in range(min(state, panel.length)):
        color = panel.expert_color if panel.actor[step] else POLICY_GREY
        left, right = step_x(step, panel.length), step_x(step + 1, panel.length)
        draw.rectangle(
            (round(left), BAR.top, max(round(right) - 1, round(left)), BAR.bottom - 1), fill=color
        )
    middle = (BAR.top + BAR.bottom - 1) / 2
    if panel.stopped_step is not None:
        x = step_x(panel.stopped_step, panel.length)
        draw.line((x, BAR.top - 6, x, BAR.bottom + 5), fill=SECONDARY_INK, width=2)
    takeover = first_expert_step(panel.actor)
    if takeover > 0 and state > takeover:
        draw_dot(draw, step_x(takeover, panel.length), middle, 7, panel.expert_color)
    if state >= panel.length:
        draw_end_cap(draw, panel.success)
    draw_step_ticks(draw, panel.length)


def draw_end_cap(draw: ImageDraw.ImageDraw, success: bool) -> None:
    cap = (PLOT_RIGHT + CAP_GAP, BAR.top, PLOT_RIGHT + CAP_GAP + BAR.height - 1, BAR.bottom - 1)
    if success:
        draw.rectangle(cap, fill=INK)
    else:
        draw.rectangle(cap, outline=INK, width=2)
        draw.line(cap, fill=INK, width=2)
        draw.line((cap[0], cap[3], cap[2], cap[1]), fill=INK, width=2)
    word = "passed" if success else "failed"
    middle = (BAR.top + BAR.bottom) / 2
    draw.text((cap[2] + 8, middle), word, fill=INK, font=font(*OUTCOME_FONT), anchor="lm")


def tick_spacing(length: int) -> int:
    """Steps between labelled ticks: about four to eight labels per axis."""
    return next(spacing for spacing in (25, 50, 100, 200) if length / spacing <= 8)


def draw_step_ticks(draw: ImageDraw.ImageDraw, length: int) -> None:
    ticks = font(*TICK_FONT)
    top = BAR.bottom + 8
    draw.text((COLUMN_LEFT, top), "step", fill=SECONDARY_INK, font=ticks)
    for step in range(0, length, tick_spacing(length)):
        draw.text(
            (step_x(step, length), top), str(step), fill=SECONDARY_INK, font=ticks, anchor="mt"
        )


def draw_clock(draw: ImageDraw.ImageDraw, speed: float, state: int) -> None:
    """Playback speed and time within the attempt, in the bottom right corner."""
    text = f"{speed:g}x   {state / CONTROL_HZ:4.1f} s"
    draw.text(
        (WIDTH - MARGIN, CLOCK_BOTTOM),
        text,
        fill=SECONDARY_INK,
        font=font(*LABEL_FONT),
        anchor="rb",
    )


def attempt_frame(
    panel: AttemptPanel, scale: ScoreScale, state: int, view: np.ndarray, pictures: np.ndarray
) -> np.ndarray:
    """One frame of an attempt segment at `state`, as (HEIGHT, WIDTH, 3) uint8."""
    image, draw = blank_frame()
    draw_caption(draw, panel.caption, panel.subcaption)
    draw_view(image, draw, view)
    draw_pictures(image, draw, pictures)
    draw_score_chart(draw, panel, scale, state)
    draw_actor_bar(draw, panel, state)
    draw_clock(draw, panel.speed, state)
    return np.asarray(image)


def attempt_frames(
    panel: AttemptPanel,
    scale: ScoreScale,
    states: Sequence[int],
    views: Mapping[int, np.ndarray],
    pictures: np.ndarray,
) -> Iterator[np.ndarray]:
    """The frames of one attempt segment. `pictures` holds the policy's pictures of every state
    from 0 to T; `views` the simulator view of every state in `states`."""
    for state in states:
        yield attempt_frame(panel, scale, state, views[state], pictures[state])


@dataclass(frozen=True)
class CardRow:
    """One policy on the result card: its unfamiliar test attempts passed per study seed."""

    name: str
    tag: str
    color: str
    passed: tuple[int, ...]

    @property
    def mean(self) -> float:
        return float(np.mean(self.passed))


CARD_RANGE = (90, 150)  # passed attempts on the card's axis
CARD_TICK = 10
CARD_ROWS_TOP, CARD_ROW_HEIGHT = 140, 50
CARD_PLOT_LEFT, CARD_PLOT_RIGHT = 500, 1100
CARD_TAG_LEFT = 390
CARD_TEXT_TOP = 500
SENTENCE_LINE_STEP = 40
FOOTNOTE_GAP = 6  # between the sentences and the footnote
FOOTNOTE_LINE_STEP = 28
REVEAL_SECONDS = 2.0  # the rows appear one by one over this time


def points_difference(passed: Sequence[int], reference: Sequence[int], attempts: int) -> float:
    """Difference of the mean passed counts, in percentage points of `attempts`."""
    return (float(np.mean(passed)) - float(np.mean(reference))) * 100 / attempts


def card_sentences(
    failure_monitor: Sequence[int],
    failure_restart: Sequence[int],
    whole: Sequence[int],
    attempts: int,
) -> list[str]:
    """The card's two sentences, in the chart's unit (mean passed of `attempts`).

    The first, that the failure monitor ("Method 1") matched whole expert attempts, states the
    study's reported result (docs/results.md); it is not derived here. The second, that
    failure_restart ("Method 2") passed more than whole expert attempts, with the difference
    also in percentage points, is checked: raises ValueError if it did not.
    """
    first, second, reference = (
        float(np.mean(passed)) for passed in (failure_monitor, failure_restart, whole)
    )
    if second <= reference:
        raise ValueError(f"failure_restart passed {second:.1f}, not more than whole attempts")
    points = points_difference(failure_restart, whole, attempts)
    matched = f"{first:.1f} against {reference:.1f} of {attempts}"
    more = f"{second - reference:.1f} more of {attempts}"
    return [
        f"Method 1 matched whole expert attempts: {matched}.",
        f"Method 2 passed {more} than whole expert attempts ({points:.1f} percentage points).",
    ]


def visible_rows(
    frame: int, rows: int, fps: int = FPS, reveal_seconds: float = REVEAL_SECONDS
) -> int:
    """Rows shown in `frame` of the card: row i appears at i / rows of the reveal time."""
    return min(rows, math.floor(frame / fps * rows / reveal_seconds) + 1)


def card_x(passed: float) -> float:
    low, high = CARD_RANGE
    return CARD_PLOT_LEFT + (passed - low) * (CARD_PLOT_RIGHT - CARD_PLOT_LEFT) / (high - low)


def wrap(text: str, typeface: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """`text` broken into lines no wider than `width` pixels, between words."""
    lines: list[str] = []
    for word in text.split():
        candidate = f"{lines[-1]} {word}" if lines else word
        if lines and typeface.getlength(candidate) <= width:
            lines[-1] = candidate
        else:
            lines.append(word)
    return lines


def draw_card_row(draw: ImageDraw.ImageDraw, index: int, row: CardRow) -> None:
    middle = CARD_ROWS_TOP + (index + 0.5) * CARD_ROW_HEIGHT
    draw.text((MARGIN, middle), row.name, fill=INK, font=font(*CARD_ROW_FONT), anchor="lm")
    if row.tag:
        draw.text(
            (CARD_TAG_LEFT, middle),
            row.tag,
            fill=SECONDARY_INK,
            font=font(*LABEL_FONT),
            anchor="lm",
        )
    for passed in row.passed:
        draw_dot(draw, card_x(passed), middle, 6, row.color)
    mean_x = card_x(row.mean)
    mean_mark = (mean_x - 3, middle - 17, mean_x + 3, middle + 17)
    draw.rectangle(mean_mark, fill=row.color, outline=SURFACE, width=1)
    draw.text(
        (CARD_PLOT_RIGHT + 20, middle),
        f"{row.mean:.1f}",
        fill=INK,
        font=font(*CARD_ROW_FONT),
        anchor="lm",
    )


def card_frame(
    heading: str,
    rows: Sequence[CardRow],
    shown_rows: int,
    lines: Sequence[str],
    footnote: str,
    show_text: bool,
) -> np.ndarray:
    """The result card with its first `shown_rows` rows; the sentences under it when
    `show_text`. Raises ValueError for a count outside `CARD_RANGE`."""
    low, high = CARD_RANGE
    if any(not low <= passed <= high for row in rows for passed in row.passed):
        raise ValueError(f"a passed count lies outside the card's axis {low} to {high}")
    image, draw = blank_frame()
    draw_caption(draw, heading, "")
    bottom = CARD_ROWS_TOP + len(rows) * CARD_ROW_HEIGHT
    ticks = font(*TICK_FONT)
    for value in range(low, high + 1, CARD_TICK):
        x = card_x(value)
        draw.line((x, CARD_ROWS_TOP, x, bottom), fill=GRID, width=1)
        draw.text((x, bottom + 8), str(value), fill=SECONDARY_INK, font=ticks, anchor="mt")
    for index, row in enumerate(rows[:shown_rows]):
        draw_card_row(draw, index, row)
    if show_text:
        top = CARD_TEXT_TOP
        for line in lines:
            draw.text((MARGIN, top), line, fill=INK, font=font(*SENTENCE_FONT))
            top += SENTENCE_LINE_STEP
        top += FOOTNOTE_GAP
        note = font(*FOOTNOTE_FONT)
        for line in wrap(footnote, note, WIDTH - 2 * MARGIN):
            draw.text((MARGIN, top), line, fill=SECONDARY_INK, font=note)
            top += FOOTNOTE_LINE_STEP
    return np.asarray(image)


def card_frames(
    heading: str,
    rows: Sequence[CardRow],
    lines: Sequence[str],
    footnote: str,
    seconds: float,
    fps: int = FPS,
) -> Iterator[np.ndarray]:
    """The result card for `seconds`: rows appear one by one, then the sentences."""
    for frame in range(round(seconds * fps)):
        shown = visible_rows(frame, len(rows), fps)
        yield card_frame(heading, rows, shown, lines, footnote, frame / fps >= REVEAL_SECONDS)


def unfamiliar_results(
    runs: Path, study_seeds: Sequence[int], names: Sequence[str]
) -> tuple[dict[str, tuple[int, ...]], int]:
    """Per policy name, unfamiliar test attempts passed in each study seed, read from
    `runs/<seed>/policies/<name>/eval_test_full.json`; and the number of unfamiliar test
    attempts. Raises ValueError unless every policy faced the same number."""
    passed: dict[str, list[int]] = {name: [] for name in names}
    counts = set()
    for seed in study_seeds:
        for name in names:
            path = runs / str(seed) / "policies" / name / "eval_test_full.json"
            conditions = json.loads(path.read_text(encoding="utf-8"))["conditions"]
            passed[name].append(unfamiliar_passed(conditions))
            counts.add(unfamiliar_count(conditions))
    if len(counts) != 1:
        raise ValueError(f"policies faced different numbers of unfamiliar attempts: {counts}")
    return {name: tuple(values) for name, values in passed.items()}, counts.pop()


def write_video(frames: Iterable[np.ndarray], path: Path, fps: int = FPS) -> int:
    """H.264 in yuv420p, no audio and no metadata, so it plays everywhere and names nothing
    of the machine it was made on. Returns the number of frames written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        path,
        format="FFMPEG",
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=None,
        macro_block_size=16,
        ffmpeg_log_level="error",
        ffmpeg_params=[
            "-crf", "20",
            "-preset", "slow",
            "-map_metadata", "-1",
            "-movflags", "+faststart",
        ],
    )  # fmt: skip
    count = 0
    try:
        for frame in frames:
            writer.append_data(frame)
            count += 1
    finally:
        writer.close()
    return count
