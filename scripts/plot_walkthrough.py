"""Draw the pictures of the teaching walkthrough from stored run files.

Every picture shows recorded data, and nothing is simulated. denoising.png also runs the stored
first policy on one recorded observation, to show its plan at each stage of sampling. Files
read, for one study seed (`--study-seed`) unless said otherwise, and pictures written to
docs/figures/walkthrough/:

attempt_strip.png         One successful expert attempt of base.hdf5: frames of both cameras at
                          evenly spaced steps along a time axis.
looks.png                 One fixed-camera frame per kind of look, from collect/whole_8000.hdf5,
                          above the share of test attempts the policy with no new data passed in
                          that kind of look (eval_test_full.json, summed over `--study-seeds`).
takeover_path.png         Hand paths (side view) of failure-monitor attempts in surface looks
                          (collect/failure_monitor_8000.hdf5): the policy's part, then the
                          expert's, over faint expert paths of base.hdf5.
denoising.png             The first policy (policies/first/policy.pt) planning 16 movements from
                          one observation of base.hdf5: the plan at several stages of sampling.
monitor_trace.png         Monitor score per step of the attempts the thresholds were set on
                          (policies/first/thresholds.json and thresholds_scores.npz).
thresholds.png            The value the firing rule compares in each of those attempts, with the
                          novelty and the failure threshold.
collection_timelines.png  Per collection method at 8,000 expert steps (collect/<method>_8000.*),
                          who moved the hand at each step of each attempt.
comparisons.png           The planned and added comparisons of the report files
                          outputs/<seeds>_budget<budget>.json, per seed, mean and interval.
expert_paths.png          Hand paths (side view) of all base.hdf5 attempts, and of attempts the
                          policy drove alone in the training look (collect/failure_monitor_8000).
study_tree.png            The first policy branching into the continued policies at 8,000 expert
                          steps, each ending in its 400 test outcomes (eval_test_full.json).

    uv run python scripts/plot_walkthrough.py --study-seed 1 --study-seeds 1 2 3 4 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")  # files only, never a window
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import to_rgb

from mtd.collect import ADDED_METHODS, PLANNED_METHODS
from mtd.contract import CONTROL_HZ
from mtd.dataset import ACTOR_EXPERT, ACTOR_POLICY
from mtd.labels import (
    COLORS,
    GRID,
    INK,
    POLICY_NAMES,
    SECONDARY_INK,
    SURFACE,
    SURFACES,
    look_name,
    one_line_name,
    style,
)
from mtd.looks import FAMILIES
from mtd.monitor import first_fire_step, sustained_peak
from mtd.policy.scheduler import NoiseScheduler
from mtd.policy.train import build_policy, load_checkpoint
from mtd.records import Outcomes, read_outcomes
from mtd.seeds import TRAINING
from mtd.study import (
    FIGURES,
    FIRST_POLICY,
    NO_NEW_DATA,
    collect_dir,
    collected_name,
    policy_dir,
    report_path,
    run_dir,
)

OUT = FIGURES / "walkthrough"
GROUPS = (TRAINING, *FAMILIES)  # every kind of look, in the order the study lists them
BUDGET = 8000  # the budget whose collection runs and policies are drawn
BUDGETS = (4000, 8000)  # the budgets whose comparisons are drawn
METHODS = (*PLANNED_METHODS, *ADDED_METHODS)

# Proprio columns 0 to 2 are the hand position (x, y, z) in metres. The side view shows y
# (from the can's bin towards the goal bin) against z (height), where the task reads as: down to
# the can, up, across, down into the bin.
_SIDEWAYS, _UP = 1, 2
# Action column 6 is the gripper: -1 opens, +1 closes.
_GRIPPER = 6
_FAILED = "#d1495b"  # attempts that failed, in the monitor pictures
_PALE = "#ecebe5"  # failed test attempts in the study tree
_LIGHT = "#c9c8c0"  # faint reference lines
_SIDE_VIEW_SIZE = (7.0, 2.9)  # inches; the side view is about four times wider than tall
# Under the study tree's narrow columns, a look name that needs two lines.
_STRIP_LOOK_NAMES = {"mixed": "several\nat once"}


def save(fig, name: str) -> None:
    fig.patch.set_facecolor(SURFACE)
    # Equal-aspect pictures leave empty bands that tight_layout cannot remove; cut them here.
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def bare(ax) -> None:
    """An axes with no frame or ticks, for pictures whose position is not a measured value."""
    ax.set_facecolor(SURFACE)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)


def label(ax, text: str, axis: str) -> None:
    getattr(ax, f"set_{axis}label")(text, fontsize=8, color=SECONDARY_INK)


def attempts_of(file: h5py.File) -> list[h5py.Group]:
    """The attempt groups of an open dataset file, in recording order."""
    group = file["attempts"]
    return [group[name] for name in sorted(group.keys())]


def collection(study_seed: int, method: str) -> tuple[Path, list[dict]]:
    """The data file of one collection run at `BUDGET` and the per-attempt list of its summary.

    Both list every started attempt in the same order, so index i is the same attempt in both
    and, because every method is given the same sequence, the same starting condition in every
    method.
    """
    stem = collect_dir(study_seed) / collected_name(method, BUDGET)
    summary = json.loads(stem.with_suffix(".json").read_text())
    return stem.with_suffix(".hdf5"), summary["attempts"]


def side_view(proprio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return proprio[:, _SIDEWAYS], proprio[:, _UP]


def first_closing_step(actions: np.ndarray) -> int:
    """The first step whose movement closes the gripper: where the can is grasped."""
    return int(np.flatnonzero(actions[:, _GRIPPER] > 0)[0])


# 1. One attempt ---------------------------------------------------------------------------------


def plot_attempt_strip(study_seed: int, frames: int = 8) -> None:
    """Both cameras at evenly spaced steps of the first successful expert attempt, each frame
    placed on a time axis at its step and enlarged without smoothing."""
    with h5py.File(run_dir(study_seed) / "base.hdf5", "r") as file:
        attempt = next(a for a in attempts_of(file) if a.attrs["success"])
        images = attempt["images"][()]
    length = len(images)
    steps = np.linspace(0, length - 1, frames).round().astype(int)
    width = (steps[1] - steps[0]) * 0.94  # one frame, in steps of the time axis
    fig, ax = plt.subplots(figsize=(11, 3.4), dpi=150)
    style(ax)
    for step in steps:
        for row, camera in enumerate((0, 1)):
            top = -row * (width * 1.06)
            ax.imshow(
                images[step, camera],
                extent=(step - width / 2, step + width / 2, top - width, top),
                interpolation="nearest",
            )
    ax.set_xlim(-width / 2 - 1, steps[-1] + width / 2 + 1)
    ax.set_ylim(-width * 2.06 - 1, 1)
    ax.set_xticks(steps, [f"{s}\n{s / CONTROL_HZ:.1f} s" for s in steps])
    ax.set_yticks([-width / 2, -width * 1.56], ["fixed\ncamera", "hand\ncamera"])
    ax.spines[["left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    label(ax, f"step of the attempt ({CONTROL_HZ} steps per second)", "x")
    fig.tight_layout()
    save(fig, "attempt_strip.png")


# 2. Looks ---------------------------------------------------------------------------------------


def representative_frames(study_seed: int, step: int) -> dict[str, np.ndarray]:
    """One fixed-camera frame per kind of look at `step`, from the whole-attempts run, where the
    expert moves from step 0 in every kind of look so the scenes are comparable.

    Training look: the frame closest to the mean training-look frame (the most typical one).
    Unfamiliar kinds: the frame farthest from that mean (the change shows most clearly).
    """
    path, listed = collection(study_seed, "whole")
    with h5py.File(path, "r") as file:
        frames = [a["images"][step, 0].astype(np.float32) for a in attempts_of(file)]
    families = np.array([a["family"] for a in listed])
    mean = np.mean([f for f, fam in zip(frames, families, strict=True) if fam == TRAINING], 0)
    distance = np.array([np.abs(f - mean).mean() for f in frames])
    chosen = {}
    for group in GROUPS:
        members = np.flatnonzero(families == group)
        pick = np.argmin if group == TRAINING else np.argmax
        chosen[group] = frames[members[pick(distance[members])]].astype(np.uint8)
    return chosen


def passed_by_look(study_seeds: list[int], policy: str) -> dict[str, tuple[int, int]]:
    """Per kind of look: test attempts one policy passed and test attempts run, over the seeds."""
    totals = {group: [0, 0] for group in GROUPS}
    for seed in study_seeds:
        outcomes = read_outcomes(policy_dir(seed, policy))
        for family, passed in zip(outcomes.families, outcomes.passed, strict=True):
            totals[family][0] += bool(passed)
            totals[family][1] += 1
    return {group: (passed, run) for group, (passed, run) in totals.items()}


def plot_looks(study_seed: int, study_seeds: list[int], step: int = 10) -> None:
    """A frame per kind of look above the share of its test attempts passed with no new data."""
    frames = representative_frames(study_seed, step)
    passed = passed_by_look(study_seeds, NO_NEW_DATA)
    fig, axes = plt.subplots(
        2, len(GROUPS), figsize=(11, 2.9), dpi=150, gridspec_kw={"height_ratios": [5, 1]}
    )
    for column, group in enumerate(GROUPS):
        top, bottom = axes[:, column]
        bare(top)
        top.imshow(frames[group], interpolation="nearest")
        top.set_title(look_name(group), fontsize=8, color=INK)
        wins, runs = passed[group]
        bare(bottom)
        bottom.barh(0, 1, height=0.5, color=GRID)
        bottom.barh(0, wins / runs, height=0.5, color=COLORS[NO_NEW_DATA])
        bottom.text(
            1, -0.55, f"{wins} of {runs} passed", ha="right", va="top", fontsize=7, color=INK
        )
        bottom.set_xlim(0, 1)
        bottom.set_ylim(-1.1, 0.4)
    fig.tight_layout(h_pad=0.2, w_pad=0.6)
    save(fig, "looks.png")


# 3. Takeover ------------------------------------------------------------------------------------


def plot_takeover_path(study_seed: int, shown: int = 2, references: int = 25) -> None:
    """Side view of the hand in surface-look attempts where the failure monitor fired: the
    policy's steps in grey, the expert's in the failure-monitor colour, over faint expert paths
    from the training data. The attempts with the latest takeover are shown, so the policy's
    part is long enough to see."""
    path, listed = collection(study_seed, "failure_monitor")
    fired = [i for i, a in enumerate(listed) if a["family"] == SURFACES and a["takeover_step"] > 0]
    fired.sort(key=lambda i: listed[i]["takeover_step"], reverse=True)
    fig, ax = plt.subplots(figsize=_SIDE_VIEW_SIZE, dpi=150)
    style(ax)
    with h5py.File(run_dir(study_seed) / "base.hdf5", "r") as file:
        for attempt in attempts_of(file)[:references]:
            ax.plot(*side_view(attempt["proprio"][()]), color=_LIGHT, lw=0.6, zorder=1)
    with h5py.File(path, "r") as file:
        groups = attempts_of(file)
        for index in fired[:shown]:
            proprio = groups[index]["proprio"][()]
            takeover = listed[index]["takeover_step"]
            y, z = side_view(proprio)
            ax.plot(y[: takeover + 1], z[: takeover + 1], color=COLORS[NO_NEW_DATA], lw=1.8)
            ax.plot(y[takeover:], z[takeover:], color=COLORS["failure_monitor"], lw=1.8)
            ax.scatter(y[takeover], z[takeover], s=40, color=INK, edgecolor=SURFACE, zorder=4, lw=1)
    ax.set_aspect("equal")
    label(ax, "sideways (m)", "x")
    label(ax, "height (m)", "y")
    fig.tight_layout()
    save(fig, "takeover_path.png")
    print(
        "takeover_path: attempts",
        fired[:shown],
        "takeover steps",
        [listed[i]["takeover_step"] for i in fired[:shown]],
    )


# 4. Denoising -----------------------------------------------------------------------------------


@torch.no_grad()
def denoising_stages(study_seed: int, step: int, noise_seed: int) -> tuple[list, np.ndarray, int]:
    """The 16-movement plan of the first policy after each step of its sampling loop.

    The loop is `NoiseScheduler.sample` written out so every intermediate plan can be kept; it
    calls the policy's own network and the same schedule. Returns the plans (raw action units,
    first = pure noise), the 16 movements the expert recorded from that step, and the number
    of movements the robot executes from a plan.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stored = load_checkpoint(policy_dir(study_seed, FIRST_POLICY) / "policy.pt", device)
    policy = build_policy(stored).to(device).eval()
    config = policy.config
    scheduler = NoiseScheduler(config.num_train_steps)
    with h5py.File(run_dir(study_seed) / "base.hdf5", "r") as file:
        attempt = next(a for a in attempts_of(file) if a.attrs["success"])
        history = slice(step - config.n_obs_steps + 1, step + 1)
        images = torch.as_tensor(attempt["images"][history], device=device)[None]
        proprio = torch.as_tensor(attempt["proprio"][history], device=device)[None]
        recorded = attempt["actions"][step : step + config.horizon]
    cond = policy.condition(images, proprio)
    generator = torch.Generator().manual_seed(noise_seed)
    x = torch.randn((1, config.horizon, recorded.shape[1]), generator=generator).to(device)
    alpha_bars = scheduler.alpha_bars.to(device)
    timesteps = scheduler.inference_timesteps(config.num_inference_steps)
    plans = [x]
    for i, t in enumerate(timesteps):
        eps = policy.predict_noise(x, torch.full((1,), t, device=device, dtype=torch.long), cond)
        abar = alpha_bars[t]
        last = i + 1 == len(timesteps)
        abar_prev = alpha_bars.new_ones(()) if last else alpha_bars[timesteps[i + 1]]
        x0 = ((x - (1 - abar).sqrt() * eps) / abar.sqrt()).clamp(-1, 1)
        eps = (x - abar.sqrt() * x0) / (1 - abar).sqrt()
        x = abar_prev.sqrt() * x0 + (1 - abar_prev).sqrt() * eps
        plans.append(x)
    if scheduler.clip_sample != 1.0:
        raise ValueError("the loop above clips to [-1, 1], which does not match the scheduler")
    unnormalised = [policy.normalizer.unnormalize("action", p)[0].cpu().numpy() for p in plans]
    return unnormalised, recorded, config.n_action_steps


def planned_path(actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the planned movements lead, summed from the hand's position (0, 0), side view."""
    moves = np.vstack([np.zeros((1, actions.shape[1])), actions])
    return np.cumsum(moves[:, _SIDEWAYS]), np.cumsum(moves[:, _UP])


def plot_denoising(study_seed: int, step: int = 40, noise_seed: int = 0) -> None:
    """The same plan at several stages of sampling, from pure noise to the finished plan,
    drawn as the path its movements would trace. Filled dots: the movements that are executed.
    Faint line: the movements the expert recorded from the same observation."""
    plans, recorded, executed = denoising_stages(study_seed, step, noise_seed)
    shown = [0, 2, 4, 6, 8, len(plans) - 1]
    fig, axes = plt.subplots(1, len(shown), figsize=(11, 3.0), dpi=150, sharex=True, sharey=True)
    for ax, stage in zip(axes, shown, strict=True):
        bare(ax)
        ax.plot(*planned_path(recorded), color=_LIGHT, lw=3, solid_capstyle="round", zorder=1)
        y, z = planned_path(plans[stage])
        ax.plot(y, z, color=SECONDARY_INK, lw=0.8, zorder=2)
        ax.scatter(y[1 : executed + 1], z[1 : executed + 1], s=14, color=INK, zorder=3)
        ax.scatter(
            y[executed + 1 :],
            z[executed + 1 :],
            s=14,
            facecolor=SURFACE,
            edgecolor=SECONDARY_INK,
            lw=0.8,
            zorder=3,
        )
        ax.scatter(0, 0, s=30, marker="s", color=COLORS["whole"], zorder=4)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{stage} of {len(plans) - 1}", fontsize=8, color=SECONDARY_INK)
    fig.supxlabel("denoising steps done", fontsize=8, color=SECONDARY_INK)
    fig.tight_layout()
    save(fig, "denoising.png")


# 5 and 6. The monitor ---------------------------------------------------------------------------


def threshold_data(study_seed: int) -> tuple[dict, list[dict], dict[str, np.ndarray]]:
    """The thresholds file, its attempt list, and each attempt's per-step monitor scores.

    The score arrays are stored under each attempt's starting-condition seed.
    """
    folder = policy_dir(study_seed, FIRST_POLICY)
    thresholds = json.loads((folder / "thresholds.json").read_text())
    with np.load(folder / "thresholds_scores.npz") as stored:
        scores = {name: stored[name] for name in stored.files}
    return thresholds, thresholds["attempts"], scores


def plot_monitor_trace(study_seed: int) -> None:
    """Score per step of successful training-look attempts (grey) and failed surface-look
    attempts, with both thresholds, the unconsulted opening, and where each line fires at the
    failure threshold."""
    thresholds, listed, scores = threshold_data(study_seed)
    consecutive, opening = thresholds["consecutive"], thresholds["opening_steps"]
    novelty = thresholds["thresholds"]["novelty"]["threshold"]
    failure = thresholds["thresholds"]["failure"]["threshold"]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    style(ax)
    ax.axvspan(0, opening, color=GRID, lw=0, zorder=0)
    groups = (
        (lambda a: a["family"] == TRAINING and a["success"], COLORS[NO_NEW_DATA], 0.25),
        (lambda a: a["family"] == SURFACES and not a["success"], _FAILED, 0.8),
    )
    fires = []
    for chosen, color, alpha in groups:
        for attempt in filter(chosen, listed):
            trace = scores[str(attempt["seed"])]
            ax.plot(trace, color=color, lw=0.6, alpha=alpha, zorder=2)
            step = first_fire_step(trace, failure, consecutive, opening)
            if step != attempt["first_fire_step_failure"]:
                raise ValueError(
                    f"attempt {attempt['seed']}: the rule fires at step {step}, "
                    f"the thresholds file says {attempt['first_fire_step_failure']}"
                )
            if step >= 0:
                fires.append((step, trace[step]))
    ax.scatter(
        *zip(*fires, strict=True),
        s=12,
        color=COLORS["failure_monitor"],
        edgecolor=SURFACE,
        lw=0.5,
        zorder=4,
    )
    ax.set_yscale("log")
    right = max(len(scores[str(a["seed"])]) for a in listed)
    for value, name, kind in (
        (novelty, "novelty threshold", "novelty_monitor"),
        (failure, "failure threshold", "failure_monitor"),
    ):
        ax.axhline(value, color=COLORS[kind], lw=1.4, zorder=3)
        ax.text(
            right * 1.01,
            value,
            name.replace(" ", "\n"),
            ha="left",
            va="center",
            fontsize=8,
            color=COLORS[kind],
        )
    ax.text(
        opening / 2,
        0.98,
        "not\nconsulted",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=7,
        color=SECONDARY_INK,
    )
    ax.set_xlim(0, right)
    label(ax, "step of the attempt", "x")
    label(ax, "monitor score", "y")
    fig.tight_layout()
    save(fig, "monitor_trace.png")
    print(f"monitor_trace: {len(fires)} lines fire at the failure threshold")


def plot_thresholds(study_seed: int) -> None:
    """Each attempt's sustained peak (the value the firing rule compares) as a dot, in three
    rows, with the novelty and the failure threshold as vertical lines."""
    thresholds, listed, scores = threshold_data(study_seed)
    consecutive, opening = thresholds["consecutive"], thresholds["opening_steps"]
    novelty = thresholds["thresholds"]["novelty"]["threshold"]
    failure = thresholds["thresholds"]["failure"]["threshold"]
    peaks = np.array([sustained_peak(scores[str(a["seed"])], consecutive, opening) for a in listed])
    training = np.array([a["family"] == TRAINING for a in listed])
    success = np.array([a["success"] for a in listed])
    rows = (
        ("training look,\npassed", training & success, COLORS[NO_NEW_DATA]),
        ("unfamiliar look,\npassed", ~training & success, SECONDARY_INK),
        ("unfamiliar look,\nfailed", ~training & ~success, _FAILED),
    )
    rng = np.random.default_rng(0)  # vertical spread of the dots only
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
    style(ax)
    for row, (_, members, color) in enumerate(rows):
        values = peaks[members]
        ax.scatter(
            values,
            row + rng.uniform(-0.28, 0.28, len(values)),
            s=10,
            color=color,
            alpha=0.8,
            lw=0,
            zorder=2,
        )
    for value, name, kind in (
        (novelty, "novelty\nthreshold", "novelty_monitor"),
        (failure, "failure\nthreshold", "failure_monitor"),
    ):
        ax.axvline(value, color=COLORS[kind], lw=1.4, zorder=3)
        ax.text(value * 1.06, -0.62, name, ha="left", va="center", fontsize=7, color=COLORS[kind])
    ax.set_xscale("log")
    ax.set_yticks(range(len(rows)), [name for name, _, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.85)
    ax.tick_params(axis="y", length=0)
    ax.spines[["left"]].set_visible(False)
    label(ax, f"highest score held for {consecutive} steps in a row after step {opening}", "x")
    fig.tight_layout()
    save(fig, "thresholds.png")

    novelty_fired = int((peaks[training & success] > novelty).sum())
    unfamiliar_fired = [
        int((peaks[m] > failure).sum()) for m in (~training & success, ~training & ~success)
    ]
    by_family = thresholds["thresholds"]
    expected_novelty = by_family["novelty"]["firing_by_family"][TRAINING]["fired_in_successes"]
    expected_failure = [
        sum(by_family["failure"]["firing_by_family"][f][key] for f in FAMILIES)
        for key in ("fired_in_successes", "fired_in_failures")
    ]
    if novelty_fired != expected_novelty or unfamiliar_fired != expected_failure:
        raise ValueError(
            f"peaks past the thresholds ({novelty_fired}, {unfamiliar_fired}) disagree with the "
            f"thresholds file ({expected_novelty}, {expected_failure})"
        )
    print(
        "thresholds: rows",
        [int(m.sum()) for _, m, _ in rows],
        "right of novelty line (training passed)",
        novelty_fired,
        "right of failure line (unfamiliar passed, failed)",
        unfamiliar_fired,
    )


# 7. Collection ----------------------------------------------------------------------------------


def who_moved(study_seed: int, method: str) -> tuple[np.ndarray, list[dict]]:
    """Per started attempt, per step: 0 not run, 1 the policy moved, 2 the expert moved."""
    path, listed = collection(study_seed, method)
    with h5py.File(path, "r") as file:
        actors = [a["actor"][()] for a in attempts_of(file)]
    grid = np.zeros((len(actors), max(len(a) for a in actors)), dtype=np.uint8)
    for row, actor in enumerate(actors):
        if not np.isin(actor, (ACTOR_POLICY, ACTOR_EXPERT)).all():
            raise ValueError(f"{path}: attempt {row} has a step moved by neither policy nor expert")
        grid[row, : len(actor)] = np.where(actor == ACTOR_EXPERT, 2, 1)
    return grid, listed


def plot_collection_timelines(study_seed: int) -> None:
    """One panel per method: one row per started attempt (the same starting condition in the
    same row of every panel), coloured by who moved the hand at each step."""
    grids = {method: who_moved(study_seed, method) for method in METHODS}
    rows = max(len(grid) for grid, _ in grids.values())
    steps = max(grid.shape[1] for grid, _ in grids.values())
    fig, axes = plt.subplots(1, len(METHODS), figsize=(11, 7.5), dpi=150, sharey=True)
    for ax, method in zip(axes, METHODS, strict=True):
        grid, listed = grids[method]
        colours = np.array([to_rgb(c) for c in (SURFACE, GRID, COLORS[method])])
        picture = np.full((rows, steps, 3), to_rgb(SURFACE))
        picture[: len(grid), : grid.shape[1]] = colours[grid]
        style(ax)
        ax.imshow(
            picture, aspect="auto", interpolation="nearest", extent=(0, steps, rows - 0.5, -0.5)
        )
        fired = [(a["fired_step"], i) for i, a in enumerate(listed) if a.get("fired_step", -1) > 0]
        if fired:
            ax.scatter(*zip(*fired, strict=True), marker="|", s=10, color=INK, lw=0.8)
        ax.set_title(POLICY_NAMES[method], fontsize=8, color=INK)
        ax.set_xticks([0, 200, 400])
        print(
            f"collection_timelines: {method} {len(grid)} attempts, "
            f"{int((grid == 2).sum())} expert steps, {len(fired)} fired ticks"
        )
    axes[0].set_yticks([0, 50, 100, 150, 200])
    label(axes[0], "starting condition, in collection order", "y")
    fig.supxlabel("step of the attempt", fontsize=8, color=SECONDARY_INK)
    fig.tight_layout()
    save(fig, "collection_timelines.png")


# 8. Comparisons ---------------------------------------------------------------------------------


def comparison_name(key: str) -> str:
    first, second = key.split(" - ")
    return f"{one_line_name(first)}  minus  {one_line_name(second)}"


def plot_comparisons(study_seeds: list[int]) -> None:
    """Per comparison and budget: one small dot per seed, the estimate, and its 95 percent
    interval; rows whose interval excludes zero in full ink."""
    reports = {
        b: json.loads(report_path(study_seeds, b).with_suffix(".json").read_text()) for b in BUDGETS
    }
    first = reports[BUDGETS[0]]
    planned, added = list(first["comparisons"]), list(first["added_comparisons"])
    positions = [*range(len(planned)), *(len(planned) + 0.8 + i for i in range(len(added)))]
    fig, axes = plt.subplots(1, len(BUDGETS), figsize=(10, 3.3), dpi=150, sharex=True, sharey=True)
    for ax, budget in zip(axes, BUDGETS, strict=True):
        report = reports[budget]
        entries = [report["comparisons"][k]["unfamiliar"] for k in planned]
        entries += [report["added_comparisons"][k]["unfamiliar"] for k in added]
        style(ax)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.axvline(0, color=SECONDARY_INK, lw=0.8)
        ax.axhline(len(planned) - 0.1, color=GRID, lw=0.8)
        for y, entry in zip(positions, entries, strict=True):
            low, high = (100 * v for v in entry["interval"])
            # Secondary ink is too close to ink at this size, so intervals that include zero
            # use the faint reference colour.
            color = INK if low > 0 or high < 0 else _LIGHT
            seeds = 100 * np.array(list(entry["per_seed"].values()))
            ax.plot([low, high], [y, y], color=color, lw=2.4, solid_capstyle="butt", zorder=2)
            ax.scatter(seeds, np.full(len(seeds), y - 0.22), s=7, color=color, zorder=3)
            ax.scatter(100 * entry["estimate"], y, s=46, color=color, edgecolor=SURFACE, zorder=4)
        ax.set_title(f"{budget:,} expert steps", fontsize=8, color=INK)
    axes[0].set_yticks(positions, [comparison_name(k) for k in (*planned, *added)])
    axes[0].set_ylim(positions[-1] + 0.6, -0.6)
    axes[0].tick_params(axis="y", length=0)
    fig.supxlabel(
        "difference in unfamiliar test attempts passed (percentage points)",
        fontsize=8,
        color=SECONDARY_INK,
    )
    fig.tight_layout()
    save(fig, "comparisons.png")


# 9. Expert paths --------------------------------------------------------------------------------


def plot_expert_paths(study_seed: int, shown: int = 3) -> None:
    """Side view of every training attempt of the expert, a dot where each grasped the can, and
    on top attempts the policy completed alone in the training look. Of those, the ones shown
    grasp the can nearest, farthest and midway from the goal bin, so they span the bundle."""
    fig, ax = plt.subplots(figsize=_SIDE_VIEW_SIZE, dpi=150)
    style(ax)
    grasps = []
    with h5py.File(run_dir(study_seed) / "base.hdf5", "r") as file:
        for attempt in attempts_of(file):
            proprio, actions = attempt["proprio"][()], attempt["actions"][()]
            ax.plot(*side_view(proprio), color=_LIGHT, lw=0.4, alpha=0.6, zorder=1)
            grasps.append(proprio[first_closing_step(actions)])
    ax.scatter(*side_view(np.array(grasps)), s=4, color=SECONDARY_INK, lw=0, zorder=2)
    path, listed = collection(study_seed, "failure_monitor")
    alone = [
        i
        for i, a in enumerate(listed)
        if a["family"] == TRAINING and a["takeover_step"] < 0 and a["success"]
    ]
    with h5py.File(path, "r") as file:
        groups = attempts_of(file)
        paths = {}
        for index in alone:
            if not (groups[index]["actor"][()] == ACTOR_POLICY).all():
                raise ValueError(f"{path}: attempt {index} is listed without takeover but is not")
            proprio, actions = groups[index]["proprio"][()], groups[index]["actions"][()]
            paths[index] = (proprio, proprio[first_closing_step(actions), _SIDEWAYS])
    by_grasp = sorted(paths, key=lambda i: paths[i][1])
    chosen = [by_grasp[round(q * (len(by_grasp) - 1))] for q in np.linspace(0, 1, shown)]
    for index in chosen:
        ax.plot(*side_view(paths[index][0]), color=INK, lw=1.4, zorder=3)
    ax.set_aspect("equal")
    label(ax, "sideways (m)", "x")
    label(ax, "height (m)", "y")
    fig.tight_layout()
    save(fig, "expert_paths.png")
    print(
        f"expert_paths: {len(grasps)} expert attempts, {len(alone)} policy-alone candidates, "
        f"shown {chosen}"
    )


# 10. Study tree ---------------------------------------------------------------------------------


def plot_study_tree(study_seed: int, gap: int = 12) -> None:
    """The first policy branching into the continued policies, each branch ending in a strip of
    its test outcomes: a filled cell per passed test attempt, a pale one per failed attempt."""
    policies = [(NO_NEW_DATA, NO_NEW_DATA), *((m, collected_name(m, BUDGET)) for m in METHODS)]
    outcomes: dict[str, Outcomes] = {
        kind: read_outcomes(policy_dir(study_seed, folder)) for kind, folder in policies
    }
    families = outcomes[NO_NEW_DATA].families
    if any(o.families != families for o in outcomes.values()):
        raise ValueError(f"the policies of seed {study_seed} ran different test lists")
    split = families.count(TRAINING)
    if families[:split] != [TRAINING] * split:
        raise ValueError("the test list must start with all its training-look attempts")
    columns = len(families) + gap
    fig = plt.figure(figsize=(11, 3.4), dpi=150)
    tree = fig.add_axes((0.01, 0.12, 0.17, 0.86))
    strips = fig.add_axes((0.19, 0.12, 0.80, 0.86), sharey=tree)
    bare(tree)
    bare(strips)
    rows = len(policies)
    root = (rows - 1) / 2
    for row, (kind, _) in enumerate(policies):
        curve = np.linspace(0, 1, 50)
        ease = (1 - np.cos(np.pi * curve)) / 2
        tree.plot(0.12 + 0.5 * curve, root + (row - root) * ease, color=COLORS[kind], lw=1.6)
        tree.plot([0.62, 1.0], [row, row], color=COLORS[kind], lw=1.6)
        tree.text(
            0.98,
            row - 0.2,
            one_line_name(kind),
            ha="right",
            va="bottom",
            fontsize=7,
            color=INK,
        )
        passed = outcomes[kind].passed
        cells = np.full((1, columns, 3), to_rgb(SURFACE))
        colours = np.where(passed[:, None], to_rgb(COLORS[kind]), to_rgb(_PALE))
        cells[0, :split] = colours[:split]
        cells[0, split + gap :] = colours[split:]
        strips.imshow(
            cells, aspect="auto", interpolation="nearest", extent=(0, columns, row + 0.3, row - 0.3)
        )
        print(
            f"study_tree: {kind} passed {int(passed[:split].sum())} of {split} training, "
            f"{int(passed[split:].sum())} of {len(passed) - split} unfamiliar"
        )
    tree.scatter(0.12, root, s=60, color=INK, zorder=3)
    tree.text(0.12, root + 0.45, "first\npolicy", ha="center", va="top", fontsize=7, color=INK)
    tree.set_xlim(0, 1)
    start = 0
    for group in GROUPS:
        count = families.count(group)
        offset = 0 if group == TRAINING else gap
        name = _STRIP_LOOK_NAMES.get(group, look_name(group))
        strips.text(
            start + offset + count / 2,
            rows - 0.55,
            name,
            ha="center",
            va="top",
            fontsize=7,
            color=SECONDARY_INK,
        )
        start += count
    strips.set_xlim(0, columns)
    strips.set_ylim(rows - 0.1, -0.6)
    save(fig, "study_tree.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--study-seed",
        type=int,
        default=1,
        help="the seed whose attempts, policies and collection runs are drawn",
    )
    parser.add_argument(
        "--study-seeds",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5],
        help="the seeds summed in looks.png and compared in comparisons.png",
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    seed = args.study_seed
    plot_attempt_strip(seed)
    plot_looks(seed, args.study_seeds)
    plot_takeover_path(seed)
    plot_denoising(seed)
    plot_monitor_trace(seed)
    plot_thresholds(seed)
    plot_collection_timelines(seed)
    plot_comparisons(args.study_seeds)
    plot_expert_paths(seed)
    plot_study_tree(seed)
    print(f"wrote 10 figures to {OUT}")


if __name__ == "__main__":
    main()
