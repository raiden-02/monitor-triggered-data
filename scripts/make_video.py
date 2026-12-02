"""Render a 30-second video of the study from its run files.

Four recorded attempts of one study seed are replayed in the simulator, off screen, to render a
larger view of the fixed camera; every replay is checked against its recording (mtd.replay).
Each attempt is shown beside the pictures the policy received, the failure monitor's score and
who moved the hand (mtd.video). A result card follows, read from the test results of every
given study seed. Writes docs/media/monitor_triggered_data.mp4:

    uv run python scripts/make_video.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain

import numpy as np
from export_viewer import display_name
from plot_result import _COLORS, _NAMES

from mtd.dataset import DatasetReader
from mtd.env import ArmEnv
from mtd.replay import Recording, replay
from mtd.study import (
    FIRST_POLICY,
    NO_NEW_DATA,
    ROOT,
    RUNS,
    collect_dir,
    collected_name,
    load_config,
    policy_dir,
)
from mtd.video import (
    FPS,
    INK,
    SECONDARY_INK,
    AttemptPanel,
    CardRow,
    ScoreScale,
    attempt_frames,
    card_frames,
    card_sentences,
    frame_states,
    log_range,
    unfamiliar_results,
    write_video,
)
from mtd.viewer import check_same_start, first_policy_scorer, joined_score, score_prefix

OUT = ROOT / "docs" / "media" / "monitor_triggered_data.mp4"
VIEW_SIZE = 480  # the simulator view's side in the frame layout
TRAINING_CONDITION, SURFACES_CONDITION = 0, 2  # collection conditions shown
CARD_SECONDS = 6.5
# The result card's rows, top to bottom, with the tags of the two methods the video shows.
CARD_ORDER = (
    NO_NEW_DATA,
    "whole",
    "novelty_monitor",
    "random_time",
    "failure_monitor",
    "failure_restart",
)
CARD_TAGS = {"failure_monitor": "Method 1", "failure_restart": "Method 2"}
FOOTNOTE = (
    "Method 2 was added after the first three of five repetitions and needs an exact reset of "
    "the scene. One task, in simulation."
)


@dataclass(frozen=True)
class Recorded:
    """One recorded attempt, as the video needs it."""

    recording: Recording
    actor: np.ndarray
    score: np.ndarray  # the leading steps the monitor scored
    start: tuple[int, dict]  # (seed, look), to check that attempts start alike
    takeover_step: int
    fired_step: int


def read_attempt(study_seed: int, budget: int, method: str, condition: int) -> Recorded:
    path = collect_dir(study_seed) / f"{collected_name(method, budget)}.hdf5"
    with DatasetReader(path) as reader:
        name = reader.attempt_names()[condition]
        info = reader.info(name)
        return Recorded(
            recording=Recording.read(reader, name),
            actor=reader.array(name, "actor"),
            score=score_prefix(reader.array(name, "monitor_score")),
            start=(info.seed, info.look),
            takeover_step=info.takeover_step,
            fired_step=info.fired_step,
        )


def policy_alone_score(study_seed: int, policy_run: Recorded, monitored: Recorded) -> np.ndarray:
    """The monitor's score over the whole attempt in which the policy moved the hand alone:
    recorded up to the firing in `monitored`, computed from the recorded pictures after it."""
    scorer = first_policy_scorer(study_seed)
    computed = scorer(policy_run.recording.images, policy_run.recording.proprio)
    score, difference = joined_score(monitored.score, computed)
    print(f"policy-alone score: largest relative difference from the recording {difference:.2e}")
    return score


def panels(study_seed: int, budget: int) -> tuple[list[tuple[AttemptPanel, Recorded]], float]:
    """The four attempt segments, in order, and the failure threshold."""
    thresholds = json.loads(
        (policy_dir(study_seed, FIRST_POLICY) / "thresholds.json").read_text(encoding="utf-8")
    )
    threshold = thresholds["thresholds"]["failure"]["threshold"]
    familiar = read_attempt(study_seed, budget, "failure_monitor", TRAINING_CONDITION)
    alone = read_attempt(study_seed, budget, "random_time", SURFACES_CONDITION)
    taken_over = read_attempt(study_seed, budget, "failure_monitor", SURFACES_CONDITION)
    restarted = read_attempt(study_seed, budget, "failure_restart", SURFACES_CONDITION)
    check_same_start(
        {name: r.start for name, r in (("B", alone), ("C", taken_over), ("D", restarted))}
    )
    if familiar.takeover_step >= 0 or alone.takeover_step >= 0:
        raise ValueError("attempts A and B must be moved by the policy alone")
    if restarted.fired_step != taken_over.takeover_step:
        raise ValueError("the restart must follow the firing shown in attempt C")
    failure = _COLORS["failure_monitor"]
    segments = [
        AttemptPanel(
            caption="A robot policy learned this task from 200 expert attempts.",
            subcaption="Its monitor score stays low.",
            actor=familiar.actor,
            success=familiar.recording.success,
            expert_color=failure,
            score=familiar.score,
            score_color=INK,
            speed=1.5,
        ),
        AttemptPanel(
            caption="Change the surfaces and the same policy fails.",
            subcaption="The monitor's score rises above its threshold.",
            actor=alone.actor,
            success=alone.recording.success,
            expert_color=_COLORS["random_time"],
            score=policy_alone_score(study_seed, alone, taken_over),
            score_color=INK,
            speed=4,
        ),
        AttemptPanel(
            caption="Method 1: when the monitor fires, an expert takes over.",
            subcaption="Only the expert's steps are recorded as new training data.",
            actor=taken_over.actor,
            success=taken_over.recording.success,
            expert_color=failure,
            score=taken_over.score,
            score_color=INK,
            speed=1.5,
            fired_step=taken_over.takeover_step,
            fired_color=failure,
        ),
        AttemptPanel(
            caption="Method 2: when the monitor fires, the scene is put back.",
            subcaption="The expert records the whole attempt from its first step.",
            actor=restarted.actor,
            success=restarted.recording.success,
            expert_color=_COLORS["failure_restart"],
            score=taken_over.score,
            score_color=SECONDARY_INK,
            speed=1.5,
            score_still=True,
            fired_step=restarted.fired_step,
            fired_color=SECONDARY_INK,
            stopped_step=restarted.fired_step,
        ),
    ]
    recorded = [familiar, alone, taken_over, restarted]
    return list(zip(segments, recorded, strict=True)), threshold


def attempt_segments(
    segments: list[tuple[AttemptPanel, Recorded]], scale: ScoreScale, env: ArmEnv
) -> Iterator[np.ndarray]:
    """Replay each attempt, check it against its recording and yield its frames."""
    view_size = min(VIEW_SIZE, env.largest_view_size())
    for panel, recorded in segments:
        states = frame_states(panel.length, panel.speed)
        result = replay(env, recorded.recording, view_size, set(states))
        pictures = np.concatenate([recorded.recording.images, result.end_pictures[None]])
        print(
            f"{panel.caption[:40]!r}: {panel.length} steps, view {view_size} px, "
            f"largest picture difference {result.largest_difference}, "
            f"differing values {result.differing_values}, "
            f"{panel.speed:g}x, {len(states) / FPS:.2f} s"
        )
        yield from attempt_frames(panel, scale, states, result.views, pictures)


def result_card(study_seeds: list[int], budget: int) -> Iterator[np.ndarray]:
    names = {key: key if key == NO_NEW_DATA else collected_name(key, budget) for key in CARD_ORDER}
    passed, attempts = unfamiliar_results(RUNS, study_seeds, list(names.values()))
    rows = [
        CardRow(
            name=display_name(_NAMES[key]),
            tag=CARD_TAGS.get(key, ""),
            color=_COLORS[key],
            passed=passed[names[key]],
        )
        for key in CARD_ORDER
    ]
    for row in rows:
        print(f"{row.name}: {', '.join(map(str, row.passed))} (mean {row.mean:.1f})")
    lines = card_sentences(
        passed[names["failure_monitor"]],
        passed[names["failure_restart"]],
        passed[names["whole"]],
        attempts,
    )
    print(*lines, sep="\n")
    heading = f"Unfamiliar test attempts passed, of {attempts}, at {budget:,} expert steps"
    yield from card_frames(heading, rows, lines, FOOTNOTE, CARD_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seed", type=int, default=1, help="seed whose attempts are shown")
    parser.add_argument("--study-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--budget", type=int, default=8000)
    args = parser.parse_args()

    segments, threshold = panels(args.study_seed, args.budget)
    scores = np.concatenate([panel.score for panel, _ in segments])
    scale = ScoreScale(*log_range([*scores, threshold]), threshold, _COLORS["failure_monitor"])
    config = load_config()
    env = ArmEnv(config["task"], config["horizon"])
    try:
        frames = write_video(
            chain(
                attempt_segments(segments, scale, env), result_card(args.study_seeds, args.budget)
            ),
            OUT,
        )
    finally:
        env.close()
    size = OUT.stat().st_size
    print(f"result card: {CARD_SECONDS:.2f} s")
    print(
        f"wrote {OUT.relative_to(ROOT).as_posix()}: {frames} frames, {frames / FPS:.2f} s, ", end=""
    )
    print(f"{size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
