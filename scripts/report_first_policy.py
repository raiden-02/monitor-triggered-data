"""Summarise a policy's monitored evaluations: success and monitor firing per look family.

Reads, from runs/<study_seed>/policies/<name>/: eval_<set>_monitor.json and its scores for the
test set and the collect-split looks, and calibration.json. Writes outputs/first_policy.png and
outputs/first_policy.json. Per look family: the policy's success rate, the share of attempts in
which the monitor fires, and the same share counting only firing after the opening steps
(`report_opening_steps`). Also: step-level ROC areas (unfamiliar-look steps against
training-look test steps) and, per step of the opening, the share of training-look steps above
the threshold.

    uv run python scripts/report_first_policy.py --study-seed 0 --policy first
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")  # files only, never a window
import matplotlib.pyplot as plt
import numpy as np

from mtd.evaluate import first_fire_step, step_auroc
from mtd.looks import FAMILIES
from mtd.seeds import TRAINING
from mtd.study import OUTPUTS, load_config, policy_dir

_SUCCESS_COLOR = "#2a6f97"
_FIRE_COLOR = "#e07a1f"
_LATE_FIRE_COLOR = "#f2c08f"


def _attempt_scores(folder, name: str, evaluation: dict) -> dict[str, list[np.ndarray]]:
    """Per family, the per-step monitor scores of every attempt."""
    scores = np.load(folder / f"{name}_scores.npz")
    grouped: dict[str, list[np.ndarray]] = {}
    for row in evaluation["conditions"]:
        grouped.setdefault(row["family"], []).append(scores[str(row["seed"])])
    return grouped


def _late_firing(scores: list[np.ndarray], threshold: float, consecutive: int, opening: int):
    """Share of attempts that fire after the opening steps, and the median step it happens."""
    steps = [first_fire_step(s[opening:], threshold, consecutive) for s in scores]
    fired = [opening + step for step in steps if step >= 0]
    return len(fired) / len(scores), (float(np.median(fired)) if fired else None)


def _panel(ax, summary: dict, families: list[str], title: str) -> None:
    x = np.arange(len(families))
    width = 0.27
    success = np.array([summary[f]["success_rate"] for f in families])
    low_high = np.array([summary[f]["success_interval"] for f in families])
    ax.bar(x - width, success, width, color=_SUCCESS_COLOR, label="policy succeeds")
    ax.errorbar(
        x - width,
        success,
        # Clipped: the interval bound can sit a rounding error inside an estimate of 0 or 1.
        yerr=np.clip([success - low_high[:, 0], low_high[:, 1] - success], 0.0, None),
        fmt="none",
        ecolor="#1d1d1d",
        elinewidth=0.8,
        capsize=2,
    )
    fire = [summary[f]["fire_rate"] for f in families]
    late = [summary[f]["fire_rate_after_opening"] for f in families]
    ax.bar(x, fire, width, color=_FIRE_COLOR, label="monitor fires")
    ax.bar(x + width, late, width, color=_LATE_FIRE_COLOR, label="fires after the opening")
    ax.set_xticks(x, [f if f != TRAINING else "training look" for f in families], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)


def plot(test: dict, collect: dict, path) -> None:
    """Per family: success (with 95 percent interval), monitor firing, and firing after the
    opening; test looks on the left, collect-split looks on the right."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9, 3.4), dpi=130, gridspec_kw={"width_ratios": [6, 5]}, sharey=True
    )
    _panel(left, test, [TRAINING, *FAMILIES], "test looks")
    _panel(right, collect, list(FAMILIES), "collect looks")
    left.set_ylabel("share of attempts")
    left.legend(fontsize=7, frameon=False, loc="lower left", ncols=3, bbox_to_anchor=(0, 1.08))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seed", type=int, default=0)
    parser.add_argument("--policy", default="first")
    args = parser.parse_args()
    folder = policy_dir(args.study_seed, args.policy)

    monitor_settings = load_config()["monitor"]
    consecutive = monitor_settings["consecutive"]
    opening = monitor_settings["report_opening_steps"]

    test = json.loads((folder / "eval_test_reduced_monitor.json").read_text())
    collect = json.loads((folder / "eval_collect_looks_monitor.json").read_text())
    threshold = test["threshold"]
    test_scores = _attempt_scores(folder, "eval_test_reduced_monitor", test)
    collect_scores = _attempt_scores(folder, "eval_collect_looks_monitor", collect)
    for evaluation, scores in ((test, test_scores), (collect, collect_scores)):
        for family, row in evaluation["summary"].items():
            rate, median = _late_firing(scores[family], threshold, consecutive, opening)
            row["fire_rate_after_opening"] = rate
            row["median_first_fire_step_after_opening"] = median

    steps = {
        name: {f: np.concatenate(s) for f, s in groups.items()}
        for name, groups in (("test", test_scores), ("collect", collect_scores))
    }
    familiar = steps["test"][TRAINING]
    opening_scores = np.stack([s[:opening] for s in test_scores[TRAINING] if len(s) >= opening])
    report = {
        "policy_version": test["policy_version"],
        "monitor_version": test["monitor_version"],
        "threshold": threshold,
        "consecutive": consecutive,
        "opening_steps": opening,
        "calibration": json.loads((folder / "calibration.json").read_text()),
        "test_reduced": test["summary"],
        "collect_looks": collect["summary"],
        "step_auroc": {
            "test": test["step_auroc"],
            "collect": step_auroc(familiar, np.concatenate(list(steps["collect"].values()))),
            **{
                f"{name}_per_family": {
                    f: step_auroc(familiar, s) for f, s in groups.items() if f != TRAINING
                }
                for name, groups in steps.items()
            },
        },
        "share_of_steps_above_threshold": {
            name: {f: float(np.mean(s > threshold)) for f, s in groups.items()}
            for name, groups in steps.items()
        },
        "training_look_share_above_threshold_by_opening_step": np.round(
            (opening_scores > threshold).mean(axis=0), 3
        ).tolist(),
    }
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "first_policy.json").write_text(json.dumps(report, indent=1))
    plot(test["summary"], collect["summary"], OUTPUTS / "first_policy.png")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
