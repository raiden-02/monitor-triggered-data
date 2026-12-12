"""Record one collection run: one method, one budget of expert steps, for one study seed.

The methods and the condition sequence are described in `mtd.collect`. The monitor methods
(novelty_monitor, failure_monitor, failure_restart) run the first policy with its monitor at the
novelty or failure threshold (from fit_monitor.py). random_time copies, from the failure_monitor
run at the same budget, the share of attempts that had a takeover and the list of takeover steps,
so that run must exist first.

Writes runs/<study_seed>/collect/<method>_<budget>.hdf5 and <method>_<budget>.json (what the run
used and recorded: conditions, takeovers, expert steps per look family, takeover steps, the steps
at which the monitor fired before an expert rerun, outcomes, one row per attempt). Checks that
the file holds exactly `budget` expert steps and that exactly that many training windows are
anchored in it. Does nothing if the .json exists.

    uv run python scripts/collect_round.py --study-seed 1 --method failure_monitor --budget 4000
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial

from mtd.collect import (
    ALL_METHODS,
    MONITOR_METHODS,
    MonitorTakeover,
    RandomTimeTakeover,
    collect,
    collection_conditions,
    collection_summary,
    expert_step_count,
)
from mtd.dataset import DatasetReader, DatasetWriter, TrainingWindows
from mtd.env import ArmEnv
from mtd.monitor import RNDMonitor
from mtd.policy.runner import PolicyRunner
from mtd.policy.train import load_checkpoint
from mtd.study import (
    FIRST_POLICY,
    collect_dir,
    collected_name,
    load_config,
    monitor_path,
    policy_dir,
    wait_for_free_gpu,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seed", type=int, required=True)
    parser.add_argument("--method", choices=ALL_METHODS, required=True)
    parser.add_argument("--budget", type=int, required=True, help="expert steps to record")
    args = parser.parse_args()
    config = load_config()

    folder = collect_dir(args.study_seed)
    name = collected_name(args.method, args.budget)
    summary_path = folder / f"{name}.json"
    if summary_path.exists():
        print(f"{summary_path} exists; nothing to do")
        return
    folder.mkdir(parents=True, exist_ok=True)

    checkpoint = policy_dir(args.study_seed, FIRST_POLICY) / "policy.pt"
    settings = {"method": args.method, "budget": args.budget}
    make_policy = make_monitor = takeover = None
    if args.method != "whole":
        make_policy = partial(PolicyRunner, checkpoint)
        settings["policy_version"] = load_checkpoint(checkpoint)["policy_version"]
    if args.method in MONITOR_METHODS:
        path = monitor_path(args.study_seed, MONITOR_METHODS[args.method])
        monitor = RNDMonitor.load(path)
        make_monitor = partial(RNDMonitor.load, path)
        takeover = MonitorTakeover(
            config["monitor"]["consecutive"], config["monitor"]["opening_steps"]
        )
        settings.update(monitor_version=monitor.version, threshold=monitor.threshold)
    if args.method == "random_time":
        source = folder / f"{collected_name('failure_monitor', args.budget)}.json"
        observed = json.loads(source.read_text())["summary"]
        takeover = RandomTimeTakeover(observed["takeover_share"], tuple(observed["takeover_steps"]))
        settings["random_time"] = {"share": takeover.share, "from": source.name}

    if make_policy is not None:
        wait_for_free_gpu()
    started = time.perf_counter()
    conditions = collection_conditions(args.study_seed, config["collect"]["max_conditions"])
    partial_path = folder / f"{name}.hdf5.part"
    partial_path.unlink(missing_ok=True)
    version_id = f"{name}-s{args.study_seed}"
    records = []
    with DatasetWriter(partial_path, version_id, settings) as writer:
        for condition, attempt in collect(
            conditions,
            args.budget,
            method=args.method,
            expert_noise_std=config["base"]["expert_noise_std"],
            make_env=partial(ArmEnv, config["task"], config["horizon"]),
            make_policy=make_policy,
            make_monitor=make_monitor,
            takeover=takeover,
            workers=config["workers"],
        ):
            writer.add(attempt)
            # The step arrays are written; only the attributes are kept for the summary.
            records.append((condition, attempt.info, expert_step_count(attempt)))
            if len(records) % 10 == 0:
                spent = sum(steps for *_, steps in records)
                print(f"{len(records)} conditions, {spent} expert steps", flush=True)

    with DatasetReader(partial_path) as reader:
        recorded = reader.expert_step_count()
    anchors = len(TrainingWindows([partial_path]))
    if recorded != args.budget or anchors != args.budget:
        raise RuntimeError(
            f"{partial_path}: {recorded} expert steps and {anchors} training windows, "
            f"expected {args.budget}"
        )
    final_path = folder / f"{name}.hdf5"
    partial_path.replace(final_path)

    summary = {
        **settings,
        "dataset_version": version_id,
        "seconds": round(time.perf_counter() - started, 1),
        "file_bytes": final_path.stat().st_size,
        "training_windows": anchors,
        "summary": collection_summary(records),
        "attempts": [
            {
                "seed": c.seed,
                "family": c.family,
                "takeover_step": info.takeover_step,
                "fired_step": info.fired_step,
                "expert_steps": steps,
                "success": info.success,
                "cut": info.cut,
            }
            for c, info, steps in records
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "attempts"}, indent=1))


if __name__ == "__main__":
    main()
