"""Run a trained policy on a fixed condition set and write its success per condition.

With --monitor, the policy's fitted monitor (runs/<study_seed>/policies/<name>/monitor.pt, from
fit_monitor.py) scores every step without ever taking control. The results then also give, per
look family, how often the monitor fires and when, the per-step scores (.npz), and the area under
the ROC curve for telling unfamiliar-look steps from training-look steps.

Writes runs/<study_seed>/policies/<name>/eval_<set>[_monitor].json; does nothing if it exists.

    uv run python scripts/evaluate_policy.py --study-seed 0 --policy first --set test_reduced
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial

import numpy as np

from mtd.env import ArmEnv
from mtd.evaluate import evaluate, family_summary, first_fire_step, step_auroc
from mtd.monitor import RNDMonitor
from mtd.policy.runner import PolicyRunner
from mtd.policy.train import load_checkpoint
from mtd.seeds import TRAINING
from mtd.study import CONDITION_SETS, condition_set, load_config, policy_dir, wait_for_free_gpu


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seed", type=int, default=0)
    parser.add_argument("--policy", default="first", help="entry under `policies` in the config")
    parser.add_argument("--set", choices=CONDITION_SETS, default="test_reduced")
    parser.add_argument("--monitor", action="store_true", help="score every step")
    args = parser.parse_args()
    config = load_config()

    folder = policy_dir(args.study_seed, args.policy)
    name = f"eval_{args.set}{'_monitor' if args.monitor else ''}"
    out_path = folder / f"{name}.json"
    if out_path.exists():
        print(f"{out_path} exists; nothing to do")
        return

    checkpoint = folder / "policy.pt"
    monitor_path = folder / "monitor.pt"
    monitor = RNDMonitor.load(monitor_path) if args.monitor else None
    conditions = condition_set(config, args.study_seed, args.set)

    wait_for_free_gpu()
    started = time.perf_counter()
    results = evaluate(
        conditions,
        partial(ArmEnv, config["task"], config["horizon"]),
        partial(PolicyRunner, checkpoint),
        partial(RNDMonitor.load, monitor_path) if args.monitor else None,
        workers=config["workers"],
    )
    seconds = time.perf_counter() - started

    consecutive = config["monitor"]["consecutive"]
    threshold = monitor.threshold if monitor is not None else None
    report = {
        "policy": args.policy,
        "policy_version": load_checkpoint(checkpoint)["policy_version"],
        "condition_set": args.set,
        "seconds": round(seconds, 1),
        "summary": family_summary(results, threshold, consecutive),
        "conditions": [],
    }
    for condition, result in zip(conditions, results, strict=True):
        row = {**condition.to_dict(), "success": result.success, "steps": result.steps}
        if monitor is not None:
            row["first_fire_step"] = first_fire_step(result.scores, threshold, consecutive)
        report["conditions"].append(row)

    if monitor is not None:
        report["monitor_version"] = monitor.version
        report["threshold"] = threshold
        report["consecutive"] = consecutive
        familiar = [r.scores for r in results if r.family == TRAINING]
        unfamiliar = [r.scores for r in results if r.family != TRAINING]
        if familiar and unfamiliar:
            report["step_auroc"] = step_auroc(np.concatenate(familiar), np.concatenate(unfamiliar))
        np.savez_compressed(
            folder / f"{name}_scores.npz", **{str(r.seed): r.scores for r in results}
        )

    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in report if k != "conditions"}, indent=1))


if __name__ == "__main__":
    main()
