"""Fit the monitor on the first policy's feature vectors and set its two thresholds.

1. Fit random network distillation on the policy's feature vector of every base-data step.
2. Run the policy, with the monitor scoring every step but never taking control, on two sets of
   calibration conditions (seeds no other stage uses):
   - novelty attempts in the training look,
   - failure attempts in unfamiliar looks from the collect split, the same number per family.
3. Novelty threshold: the lowest value at which the firing rule fires in at most the configured
   share of the successful novelty attempts.
   Failure threshold: the value at which "the rule fired" best matches "the attempt failed" over
   the failure attempts (highest balanced accuracy).

The firing rule (`mtd.monitor.FiringRule`) ignores the opening steps of every attempt and fires
after a few steps in a row above the threshold.

Writes, in runs/<study_seed>/policies/first/: monitor_novelty.pt and monitor_failure.pt (the same
networks, each with its threshold and so its own version id), thresholds.json (the thresholds and
the numbers behind them: firing per look family at each threshold, the first firing step in
unfamiliar looks, sensitivity and specificity, one row per attempt) and thresholds_scores.npz
(every step's score, by seed). Does nothing if thresholds.json exists.

    uv run python scripts/fit_monitor.py --study-seed 1
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial

import numpy as np

from mtd.dataset import DatasetReader
from mtd.env import ArmEnv
from mtd.evaluate import ConditionResult, evaluate
from mtd.monitor import (
    RNDMonitor,
    failure_threshold,
    first_fire_step,
    fit,
    novelty_threshold,
    sustained_peak,
)
from mtd.policy.runner import BatchedPolicyRunner, PolicyRunner
from mtd.policy.train import load_checkpoint
from mtd.rollout import recorded_features
from mtd.stats import quartiles
from mtd.study import (
    FIRST_POLICY,
    calibration_conditions,
    condition_set,
    load_config,
    monitor_path,
    policy_dir,
    run_dir,
    wait_for_free_gpu,
)


def base_features(checkpoint, base_path) -> np.ndarray:
    """The policy's feature vectors for every step of the base data, (steps, cond_dim)."""
    runner = BatchedPolicyRunner(checkpoint, num_envs=1)
    with DatasetReader(base_path) as reader:
        return np.concatenate(
            [
                recorded_features(
                    runner, reader.array(name, "images"), reader.array(name, "proprio")
                )
                for name in reader.attempt_names()
            ]
        )


def firing_by_family(fire_steps: list[int], results: list[ConditionResult]) -> dict[str, dict]:
    """Per look family: attempts, failures, and in how many of each the rule fired."""
    outcomes = [(s >= 0, r.success, r.family) for s, r in zip(fire_steps, results, strict=True)]
    rows = {}
    for family in dict.fromkeys(r.family for r in results):
        mine = [(fired, success) for fired, success, f in outcomes if f == family]
        rows[family] = {
            "attempts": len(mine),
            "failures": sum(not success for _, success in mine),
            "fired": sum(fired for fired, _ in mine),
            "fire_rate": float(np.mean([fired for fired, _ in mine])),
            "fired_in_failures": sum(fired and not success for fired, success in mine),
            "fired_in_successes": sum(fired and success for fired, success in mine),
        }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seed", type=int, required=True)
    args = parser.parse_args()
    config = load_config()
    settings = config["monitor"]
    consecutive, opening = settings["consecutive"], settings["opening_steps"]

    folder = policy_dir(args.study_seed, FIRST_POLICY)
    summary_path = folder / "thresholds.json"
    if summary_path.exists():
        print(f"{summary_path} exists; nothing to do")
        return
    checkpoint = folder / "policy.pt"

    wait_for_free_gpu()
    started = time.perf_counter()
    features = base_features(checkpoint, run_dir(args.study_seed) / "base.hdf5")
    unthresholded = fit(features, seed=args.study_seed, **settings["fit"])
    fit_seconds = time.perf_counter() - started

    # Workers load the monitor from a file; the thresholded ones are saved below.
    scratch = folder / "monitor_unthresholded.pt"
    unthresholded.save(scratch)
    novelty_conditions = calibration_conditions(config, args.study_seed)
    failure_conditions = condition_set(config, args.study_seed, "collect_looks")
    conditions = novelty_conditions + failure_conditions
    results = evaluate(
        conditions,
        partial(ArmEnv, config["task"], config["horizon"]),
        partial(PolicyRunner, checkpoint),
        partial(RNDMonitor.load, scratch),
        workers=config["workers"],
    )
    scratch.unlink()
    novelty_results = results[: len(novelty_conditions)]
    failure_results = results[len(novelty_conditions) :]
    peaks = [sustained_peak(r.scores, consecutive, opening) for r in results]
    novelty_peaks = peaks[: len(novelty_conditions)]
    failure_peaks = peaks[len(novelty_conditions) :]

    successful_peaks = [p for p, r in zip(novelty_peaks, novelty_results, strict=True) if r.success]
    if not successful_peaks:
        raise RuntimeError("no successful novelty attempt; the threshold cannot be set")
    novelty = novelty_threshold(successful_peaks, settings["novelty"]["false_alarm_rate"])
    failure = failure_threshold(failure_peaks, [not r.success for r in failure_results])

    failed = np.array([not r.success for r in failure_results])
    summary = {
        "policy_version": load_checkpoint(checkpoint)["policy_version"],
        "consecutive": consecutive,
        "opening_steps": opening,
        "fit_steps": len(features),
        "feature_dim": int(features.shape[1]),
        "novelty_attempts": len(novelty_results),
        "novelty_successes": len(successful_peaks),
        "false_alarm_rate": settings["novelty"]["false_alarm_rate"],
        "failure_attempts": len(failure_results),
        "failure_attempts_failed": int(failed.sum()),
        "thresholds": {},
    }
    fire_steps_by_kind = {}
    for kind, threshold in (("novelty", novelty), ("failure", failure.threshold)):
        monitor = unthresholded.with_threshold(threshold)
        monitor.save(monitor_path(args.study_seed, kind))
        fire_steps = [first_fire_step(r.scores, threshold, consecutive, opening) for r in results]
        fire_steps_by_kind[kind] = fire_steps
        unfamiliar_steps = fire_steps[len(novelty_conditions) :]
        fired = np.array([step >= 0 for step in unfamiliar_steps])
        sensitivity = float(fired[failed].mean())
        specificity = float(1.0 - fired[~failed].mean())
        summary["thresholds"][kind] = {
            "threshold": threshold,
            "monitor_version": monitor.version,
            "firing_by_family": firing_by_family(fire_steps, results),
            "first_fire_step_unfamiliar": quartiles([s for s in unfamiliar_steps if s >= 0]),
            "sensitivity": sensitivity,
            "specificity": specificity,
            "balanced_accuracy": (sensitivity + specificity) / 2,
        }
    summary["fit_seconds"] = round(fit_seconds, 1)
    summary["seconds"] = round(time.perf_counter() - started, 1)
    summary["attempts"] = [
        {
            **condition.to_dict(),
            "success": result.success,
            "steps": result.steps,
            "sustained_peak": peak if np.isfinite(peak) else None,
            **{f"first_fire_step_{k}": steps[i] for k, steps in fire_steps_by_kind.items()},
        }
        for i, (condition, result, peak) in enumerate(zip(conditions, results, peaks, strict=True))
    ]

    np.savez_compressed(
        folder / "thresholds_scores.npz", **{str(r.seed): r.scores for r in results}
    )
    summary_path.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "attempts"}, indent=1))


if __name__ == "__main__":
    main()
