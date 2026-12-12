"""Replay failed evaluation attempts and draw them as frame strips, to see how the policy fails.

Picks up to --per-family failed conditions per look family from an evaluation file, replays each
attempt (attempts replay identically from their seed and look), and draws one row per attempt:
the fixed camera every --every steps. Under each row: the can's highest lift above its start
and its final distance to the goal. Writes outputs/failures_<policy>_<set>.png and a JSON with
the same numbers next to it.

    uv run python scripts/show_attempts.py --study-seed 1 --policy no_new_data
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")  # files only, never a window
import matplotlib.pyplot as plt
import numpy as np

from mtd.env import ArmEnv
from mtd.looks import Look
from mtd.policy.runner import PolicyRunner
from mtd.rollout import run_attempt
from mtd.study import OUTPUTS, load_config, policy_dir


class _ObjectTracker:
    """Wraps an environment and records the object's position after reset and every step."""

    def __init__(self, env: ArmEnv) -> None:
        self._env = env
        self.task, self.horizon = env.task, env.horizon
        self.positions: list[np.ndarray] = []
        self.goal = np.zeros(3)

    def reset(self, seed, look=None):
        obs = self._env.reset(seed, look)
        state = self._env.privileged_state()
        self.positions, self.goal = [state.object_pos], state.goal_pos
        return obs

    def step(self, action):
        result = self._env.step(action)
        self.positions.append(self._env.privileged_state().object_pos)
        return result

    def privileged_state(self):
        return self._env.privileged_state()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seed", type=int, required=True)
    parser.add_argument("--policy", default="first")
    parser.add_argument("--set", default="test_full", help="evaluation file eval_<set>.json")
    parser.add_argument("--per-family", type=int, default=1, help="failed attempts per family")
    parser.add_argument("--every", type=int, default=40, help="steps between drawn frames")
    args = parser.parse_args()
    config = load_config()

    folder = policy_dir(args.study_seed, args.policy)
    evaluation = json.loads((folder / f"eval_{args.set}.json").read_text())
    picked: dict[str, list[dict]] = {}
    for row in evaluation["conditions"]:
        failures = picked.setdefault(row["family"], [])
        if not row["success"] and len(failures) < args.per_family:
            failures.append(row)
    rows = [row for failures in picked.values() for row in failures]
    if not rows:
        print("no failed attempts to show")
        return

    env = _ObjectTracker(ArmEnv(config["task"], config["horizon"]))
    policy = PolicyRunner(folder / "policy.pt")
    columns = config["horizon"] // args.every + 1
    fig, axes = plt.subplots(len(rows), columns, figsize=(columns * 1.1, len(rows) * 1.35), dpi=110)
    axes = np.atleast_2d(axes)
    details = []
    for i, row in enumerate(rows):
        attempt = run_attempt(
            env,
            row["seed"],
            Look.from_dict(row["look"]),
            # The label evaluate_policy.py's runs carry; this attempt is never stored.
            method="evaluation",
            expert_noise_std=0.0,
            policy=policy,
        )
        positions = np.stack(env.positions)
        detail = {
            "seed": row["seed"],
            "family": row["family"],
            "replayed_success": attempt.info.success,
            "evaluated_success": row["success"],
            "max_lift_m": float(positions[:, 2].max() - positions[0, 2]),
            "final_goal_distance_m": float(np.linalg.norm(positions[-1] - env.goal)),
            "can_moved_m": float(np.linalg.norm(positions[-1, :2] - positions[0, :2])),
        }
        details.append(detail)
        for j, ax in enumerate(axes[i]):
            step = min(j * args.every, len(attempt.actor) - 1)
            ax.imshow(attempt.images[step, 0])
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"step {j * args.every}", fontsize=7)
        axes[i, 0].set_ylabel(row["family"], fontsize=7)
        axes[i, -1].set_xlabel(
            f"lift {detail['max_lift_m']:.2f} m, goal {detail['final_goal_distance_m']:.2f} m",
            fontsize=6,
        )
    fig.tight_layout(pad=0.3)
    OUTPUTS.mkdir(exist_ok=True)
    stem = OUTPUTS / f"failures_{args.policy}_{args.set}"
    fig.savefig(stem.with_suffix(".png"))
    plt.close(fig)
    stem.with_suffix(".json").write_text(json.dumps(details, indent=1))
    print(json.dumps(details, indent=1))


if __name__ == "__main__":
    main()
