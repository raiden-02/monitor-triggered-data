"""Measure how reliably the scripted expert finishes attempts, from reset and after takeover.

From reset: the expert runs whole attempts. After takeover: a disturbance drives the arm for a
random 10 to 150 steps, then the expert gets the rest of the attempt's horizon. Three kinds of
disturbance stand in for a poor policy, in equal parts:

- `wander`: smoothed random hand movements with a smoothed random gripper command.
- `push`: reach to one side of the object, low, then sweep the hand sideways through it.
- `early_grip`: head roughly toward the object, close the gripper too early, then move around.

Prints a table, writes it to outputs/expert_check.json and saves one expert attempt per task as
a video in outputs/.

Usage: uv run python scripts/expert_check.py [--seeds 100] [--workers 4]
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from mtd.contract import ACTION_DIM, CONTROL_HZ, TASKS, PrivilegedState
from mtd.env import ArmEnv
from mtd.expert import ScriptedExpert
from mtd.study import OUTPUTS

HORIZON = 400
DISTURBANCE_STEPS = (10, 150)
DISTURBANCES = ("wander", "push", "early_grip")
VIDEO_SEED = 0
VIDEO_UPSCALE = 4
# Takeover seeds are offset so their starting conditions differ from the from-reset ones.
TAKEOVER_SEED_OFFSET = 10_000

# Scene facts used only to name the cause of a failure.
_ROBOT_BASE_XY = {"Lift": np.array([-0.56, 0.0]), "PickPlaceCan": np.array([-0.5, -0.1])}
_REACH = 0.85  # horizontal distance from the robot base the hand can grasp at
_SURFACE_Z = {"Lift": 0.80, "PickPlaceCan": 0.82}
_GOAL_BIN_CENTRE = np.array([0.1, 0.28])  # PickPlaceCan: the bin split into four quadrants
_GOAL_BIN_HALF = np.array([0.2, 0.25])
_GOAL_QUADRANT_HALF = np.array([0.0975, 0.1225])


class Disturbance:
    """Scripted stand-in for a poor policy that drives the arm before the expert takes over."""

    def __init__(self, kind: str, rng: np.random.Generator) -> None:
        if kind not in DISTURBANCES:
            raise ValueError(f"unknown disturbance {kind!r}")
        self.kind = kind
        self.rng = rng
        self._smooth = np.zeros(ACTION_DIM)
        angle = rng.uniform(0.0, 2.0 * np.pi)
        self._push_direction = np.array([np.cos(angle), np.sin(angle)])
        self._push_phase = "above"  # push: above the start point, then down, then sweep
        self._grip_at = int(rng.integers(5, 40))  # early_grip: step at which the hand closes
        self._step = 0

    def act(self, state: PrivilegedState) -> np.ndarray:
        """Return the next disturbing hand movement, shape (7,), in [-1, 1]."""
        self._smooth = 0.85 * self._smooth + 0.15 * self.rng.normal(0.0, 1.0, ACTION_DIM)
        action = np.zeros(ACTION_DIM)
        if self.kind == "wander":
            action[:3] = 1.5 * self._smooth[:3]
            action[3:6] = 0.3 * self._smooth[3:6]
            action[6] = 1.0 if self._smooth[6] > 0.0 else -1.0
        elif self.kind == "push":
            action[:3] = self._push(state)
            action[6] = -1.0
        else:
            toward = state.object_pos + np.array([0.0, 0.0, 0.08]) - state.hand_pos
            action[:3] = np.clip(6.0 * toward, -0.6, 0.6) + 0.8 * self._smooth[:3]
            action[3:6] = 0.2 * self._smooth[3:6]
            action[6] = 1.0 if self._step >= self._grip_at else -1.0
        self._step += 1
        return np.clip(action, -1.0, 1.0)

    def _push(self, state: PrivilegedState) -> np.ndarray:
        """Go to a point beside the object at its height, then sweep the hand through it."""
        beside = state.object_pos.copy()
        beside[:2] -= 0.08 * self._push_direction
        if self._push_phase == "above":
            target = beside + np.array([0.0, 0.0, 0.12])
            if np.linalg.norm(target - state.hand_pos) < 0.02:
                self._push_phase = "down"
        elif self._push_phase == "down":
            target = beside
            if state.hand_pos[2] - beside[2] < 0.01:
                self._push_phase = "sweep"
        if self._push_phase == "sweep":
            return np.array([*(0.6 * self._push_direction), 0.0])
        return np.clip(8.0 * (target - state.hand_pos), -1.0, 1.0)


def failure_cause(task: str, state: PrivilegedState) -> str:
    """Name what the scene looks like at the end of a failed attempt."""
    obj = state.object_pos
    if obj[2] < _SURFACE_Z[task] - 0.05:
        return "knocked off the table"
    in_goal_bin = False
    if task == "PickPlaceCan":
        in_goal_bin = bool(np.all(np.abs(obj[:2] - _GOAL_BIN_CENTRE) < _GOAL_BIN_HALF))
        in_goal_quadrant = np.all(np.abs(obj[:2] - state.goal_pos[:2]) < _GOAL_QUADRANT_HALF)
        if in_goal_bin and not in_goal_quadrant and obj[2] < 0.92:
            return "landed in the wrong bin"
        up = 1.0 - 2.0 * (state.object_quat[0] ** 2 + state.object_quat[1] ** 2)
        if abs(up) < 0.5:
            return "can lying on its side"
    offset = obj - state.hand_pos
    if np.linalg.norm(offset[:2]) < 0.03 and abs(offset[2]) < 0.04:
        return "still holding at the horizon"
    if not in_goal_bin and np.linalg.norm(obj[:2] - _ROBOT_BASE_XY[task]) > _REACH:
        return "object out of reach"
    return "ran out of steps"


def disturbed_attempt(env: ArmEnv, seed: int, disturbance: str | None) -> dict:
    """One attempt: optional disturbance, then the expert until success or the horizon."""
    env.reset(seed)
    rng = np.random.default_rng(seed)
    takeover = 0
    done = False
    if disturbance is not None:
        takeover = int(rng.integers(DISTURBANCE_STEPS[0], DISTURBANCE_STEPS[1] + 1))
        driver = Disturbance(disturbance, rng)
        for _ in range(takeover):
            _, done = env.step(driver.act(env.privileged_state()))
            if done:
                break
    expert = ScriptedExpert(env.task)
    expert_steps = 0
    while not done and takeover + expert_steps < HORIZON:
        _, done = env.step(expert.act(env.privileged_state()))
        expert_steps += 1
    result = {
        "task": env.task,
        "seed": seed,
        "disturbance": disturbance,
        "takeover_step": takeover,
        "success": done,
        "expert_steps": expert_steps,
        "done_before_takeover": done and expert_steps == 0,
    }
    if not done:
        result["cause"] = failure_cause(env.task, env.privileged_state())
    return result


def run_batch(task: str, attempts: list[tuple[int, str | None]]) -> list[dict]:
    """Run several attempts on one simulator, which is costly to build."""
    env = ArmEnv(task, HORIZON)
    try:
        return [disturbed_attempt(env, seed, disturbance) for seed, disturbance in attempts]
    finally:
        env.close()


def summarise(results: list[dict]) -> dict:
    """Success rate, steps to success and failure causes for one group of attempts."""
    wins = [r for r in results if r["success"]]
    steps = [r["expert_steps"] for r in wins]
    return {
        "attempts": len(results),
        "success_rate": len(wins) / len(results),
        "mean_expert_steps": float(np.mean(steps)) if steps else None,
        "max_expert_steps": int(np.max(steps)) if steps else None,
        "done_before_takeover": sum(r["done_before_takeover"] for r in results),
        "failure_causes": dict(Counter(r["cause"] for r in results if not r["success"])),
        "failed_seeds": [r["seed"] for r in results if not r["success"]],
    }


def save_video(task: str, path: Path) -> int:
    """Record one expert attempt from reset through the fixed camera. Returns its length."""
    env = ArmEnv(task, HORIZON)
    try:
        obs = env.reset(VIDEO_SEED)
        expert = ScriptedExpert(task)
        frames = []
        for _ in range(HORIZON):
            frames.append(obs.images[0])
            obs, done = env.step(expert.act(env.privileged_state()))
            if done:
                break
        frames.append(obs.images[0])
    finally:
        env.close()
    big = [f.repeat(VIDEO_UPSCALE, axis=0).repeat(VIDEO_UPSCALE, axis=1) for f in frames]
    imageio.mimsave(path, big, fps=CONTROL_HZ, macro_block_size=1)
    return len(frames)


def print_table(report: dict) -> None:
    header = f"{'task':<13} {'start':<11} {'n':>4} {'success':>8} {'mean':>6} {'max':>5}  causes"
    print(header)
    print("-" * len(header))
    for task, groups in report["tasks"].items():
        for name, row in groups.items():
            mean = "-" if row["mean_expert_steps"] is None else f"{row['mean_expert_steps']:.0f}"
            peak = "-" if row["max_expert_steps"] is None else str(row["max_expert_steps"])
            causes = ", ".join(f"{k}: {v}" for k, v in row["failure_causes"].items()) or "-"
            print(
                f"{task:<13} {name:<11} {row['attempts']:>4} {row['success_rate']:>8.0%} "
                f"{mean:>6} {peak:>5}  {causes}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=100, help="attempts per task and setting")
    parser.add_argument("--workers", type=int, default=4, help="simulator processes")
    args = parser.parse_args()

    batches = []
    for task in TASKS:
        attempts: list[tuple[int, str | None]] = [(seed, None) for seed in range(args.seeds)]
        attempts += [
            (TAKEOVER_SEED_OFFSET + i, DISTURBANCES[i % len(DISTURBANCES)])
            for i in range(args.seeds)
        ]
        size = -(-len(attempts) // args.workers)
        batches += [(task, attempts[i : i + size]) for i in range(0, len(attempts), size)]

    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_batch, task, attempts) for task, attempts in batches]
        results = [r for future in futures for r in future.result()]

    report: dict = {"horizon": HORIZON, "disturbance_steps": DISTURBANCE_STEPS, "tasks": {}}
    for task in TASKS:
        mine = [r for r in results if r["task"] == task]
        groups = {"reset": summarise([r for r in mine if r["disturbance"] is None])}
        takeover = [r for r in mine if r["disturbance"] is not None]
        groups["takeover"] = summarise(takeover)
        for kind in DISTURBANCES:
            groups[kind] = summarise([r for r in takeover if r["disturbance"] == kind])
        report["tasks"][task] = groups

    OUTPUTS.mkdir(exist_ok=True)
    report["videos"] = {}
    for task in TASKS:
        video = OUTPUTS / f"expert_{task}.mp4"
        report["videos"][video.relative_to(OUTPUTS.parent).as_posix()] = save_video(task, video)
    report["seconds"] = round(time.perf_counter() - started, 1)
    (OUTPUTS / "expert_check.json").write_text(json.dumps(report, indent=2))

    print_table(report)
    print(f"\n{report['seconds']} s; written to outputs/expert_check.json")


if __name__ == "__main__":
    main()
