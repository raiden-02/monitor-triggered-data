"""Continue training the first policy on the base data plus one collection run's data, or on the
base data alone.

Every continued policy gets the same number of updates, learning rate and training seed
(`continue` in configs/study.yaml), so the collected data is the only thing that differs between
methods. The run with no new data shows what the extra updates do on their own.

Writes runs/<study_seed>/policies/<method>_<budget>/ (or no_new_data/): policy.pt, loss.jsonl
and train.json. Does nothing if train.json exists. Waits while other programs use more than half
of the GPU.

    uv run python scripts/continue_policy.py --study-seed 0 --method whole --budget 4000
    uv run python scripts/continue_policy.py --study-seed 0
"""

from __future__ import annotations

import argparse
import json
import time

from mtd.collect import COLLECTION_METHODS
from mtd.policy.train import TrainConfig, load_checkpoint, read_loss_log, train
from mtd.study import (
    FIRST_POLICY,
    NO_NEW_DATA,
    collect_dir,
    collected_name,
    load_config,
    policy_dir,
    run_dir,
    wait_for_free_gpu,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seed", type=int, default=0)
    parser.add_argument("--method", choices=COLLECTION_METHODS, help="omit for no new data")
    parser.add_argument("--budget", type=int, help="the collection run's budget")
    args = parser.parse_args()
    if (args.method is None) != (args.budget is None):
        parser.error("--method and --budget go together")
    settings = load_config()["continue"]

    datasets = [run_dir(args.study_seed) / "base.hdf5"]
    if args.method is None:
        name = NO_NEW_DATA
    else:
        name = collected_name(args.method, args.budget)
        datasets.append(collect_dir(args.study_seed) / f"{name}.hdf5")
        if not datasets[-1].exists():
            raise FileNotFoundError(f"{datasets[-1]} missing; run collect_round.py first")
    out = policy_dir(args.study_seed, name)
    summary_path = out / "train.json"
    if summary_path.exists():
        print(f"{summary_path} exists; nothing to do")
        return

    start = policy_dir(args.study_seed, FIRST_POLICY) / "policy.pt"
    wait_for_free_gpu()
    started = time.perf_counter()
    config = TrainConfig(lr=settings["lr"], seed=args.study_seed)
    checkpoint = train(datasets, out, settings["updates"], config, init_checkpoint=start)
    seconds = time.perf_counter() - started

    stored = load_checkpoint(checkpoint)
    records = read_loss_log(out)
    summary = {
        "settings": settings,
        "datasets": [path.name for path in datasets],
        "dataset_versions": stored["dataset_versions"],
        "policy_version": stored["policy_version"],
        "parent_policy_version": stored["parent_policy_version"],
        "first_loss": records[0]["loss"],
        "final_loss": records[-1]["loss"],
        "updates_per_second": round(settings["updates"] / seconds, 1),
        "seconds": round(seconds, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
