"""Fit the monitor on a policy's feature vectors and set its threshold.

1. Fit random network distillation on the policy's feature vector of every base-data step.
2. Run the policy, with the monitor scoring every step, on the calibration conditions (training
   look, seeds no other stage uses).
3. Set the threshold so that the configured share of steps from the successful calibration
   attempts lies above it.

Writes runs/<study_seed>/policies/<name>/monitor.pt, calibration.json and
calibration_scores.npz; does nothing if calibration.json exists.

    uv run python scripts/fit_monitor.py --study-seed 0 --policy first
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial

import numpy as np

from mtd.dataset import DatasetReader
from mtd.env import ArmEnv
from mtd.evaluate import evaluate
from mtd.monitor import RNDMonitor, calibrate, fit
from mtd.policy.runner import BatchedPolicyRunner, PolicyRunner
from mtd.rollout import recorded_features
from mtd.study import calibration_conditions, load_config, policy_dir, run_dir, wait_for_free_gpu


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seed", type=int, default=0)
    parser.add_argument("--policy", default="first", help="entry under `policies` in the config")
    args = parser.parse_args()
    config = load_config()
    settings = config["monitor"]

    folder = policy_dir(args.study_seed, args.policy)
    summary_path = folder / "calibration.json"
    if summary_path.exists():
        print(f"{summary_path} exists; nothing to do")
        return
    checkpoint = folder / "policy.pt"

    wait_for_free_gpu()
    started = time.perf_counter()
    features = base_features(checkpoint, run_dir(args.study_seed) / "base.hdf5")
    unthresholded = fit(features, seed=args.study_seed, **settings["fit"])
    fit_scores = unthresholded.score(features)
    fit_seconds = time.perf_counter() - started

    # Workers load the monitor from a file; the thresholded one replaces it below.
    scratch = folder / "monitor_unthresholded.pt"
    unthresholded.save(scratch)
    conditions = calibration_conditions(config, args.study_seed)
    results = evaluate(
        conditions,
        partial(ArmEnv, config["task"], config["horizon"]),
        partial(PolicyRunner, checkpoint),
        partial(RNDMonitor.load, scratch),
        workers=config["workers"],
    )
    scratch.unlink()

    successful = [r.scores for r in results if r.success]
    if not successful:
        raise RuntimeError("no successful calibration attempt; the threshold cannot be set")
    calibration_scores = np.concatenate(successful)
    threshold = calibrate(calibration_scores, settings["false_alarm_rate"])
    monitor = unthresholded.with_threshold(threshold)
    monitor.save(folder / "monitor.pt")
    np.savez_compressed(
        folder / "calibration_scores.npz", **{str(r.seed): r.scores for r in results}
    )

    summary = {
        "monitor_version": monitor.version,
        "threshold": threshold,
        "false_alarm_rate": settings["false_alarm_rate"],
        "fit_steps": len(features),
        "feature_dim": int(features.shape[1]),
        "fit_score_median": float(np.median(fit_scores)),
        "calibration_attempts": len(results),
        "calibration_successes": len(successful),
        "calibration_steps": int(calibration_scores.size),
        "calibration_score_median": float(np.median(calibration_scores)),
        "share_of_calibration_steps_above": float(np.mean(calibration_scores > threshold)),
        "fit_seconds": round(fit_seconds, 1),
        "seconds": round(time.perf_counter() - started, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
