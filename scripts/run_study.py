"""Run the per-seed procedure (protocol section 5) for some study seeds and budgets.

Stages for one study seed and one budget, in order, each one a script of this folder:

1. collect_base.py        expert attempts in the training look
2. train_policy.py        the first policy
3. fit_monitor.py         the monitor and its novelty and failure thresholds
4. collect_round.py       whole, novelty_monitor, failure_monitor, random_time (random_time
                          needs the failure_monitor run)
5. continue_policy.py     the first policy continued with no new data and on each method's data
6. evaluate_policy.py     every continued policy on the full test list
7. for each method of `mtd.collect.ADDED_METHODS` (failure_restart): collect_round.py,
   continue_policy.py and evaluate_policy.py, after every stage of the four planned methods

The run goes budget by budget, and within a budget seed by seed, so the first budget is complete
for every seed before the next budget starts.

Every stage skips itself when its output exists, so a stopped run restarts where it stopped. Every
stage that uses the GPU first waits while other programs use more than half of it. Each stage's
output goes to runs/<study_seed>/logs/<stage>.log. A failing stage is tried again after a pause
(another program taking GPU memory for a moment is the usual cause); if it keeps failing, the run
stops. The run also stops before a stage when the drive is nearly full. While it runs, the
computer is kept from going to sleep (Windows only).

    uv run python scripts/run_study.py --study-seeds 1 2 3 --budgets 4000 8000
    uv run python scripts/run_study.py --study-seeds 1 --budgets 4000 --dry-run
"""

from __future__ import annotations

import argparse
import ctypes
import shutil
import subprocess
import sys
import time
from pathlib import Path

from mtd.collect import ADDED_METHODS, COLLECTION_METHODS
from mtd.study import FIRST_POLICY, NO_NEW_DATA, RUNS, collected_name, run_dir

SCRIPTS = Path(__file__).resolve().parent

# A stage is run at most this many times before the run stops.
_TRIES = 3
_PAUSE_BETWEEN_TRIES_S = 120
# One seed at one budget writes about 4 GB. Below this much free space no stage is started.
_MIN_FREE_BYTES = 4 * 1024**3

# SetThreadExecutionState flags: keep the setting until it is cleared, and keep the system awake.
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def stages(study_seed: int, budget: int) -> list[tuple[str, list[str]]]:
    """(log name, script and arguments) for every stage, in the order they run."""
    seed = ["--study-seed", str(study_seed)]

    def collect_stage(method: str) -> tuple[str, list[str]]:
        name = collected_name(method, budget)
        return (
            f"collect_{name}",
            ["collect_round.py", *seed, "--method", method, "--budget", str(budget)],
        )

    def continue_stage(method: str) -> tuple[str, list[str]]:
        name = collected_name(method, budget)
        return (
            f"continue_{name}",
            ["continue_policy.py", *seed, "--method", method, "--budget", str(budget)],
        )

    def evaluate_stage(policy: str) -> tuple[str, list[str]]:
        return (
            f"evaluate_{policy}",
            ["evaluate_policy.py", *seed, "--policy", policy, "--set", "test_full"],
        )

    plan = [
        ("collect_base", ["collect_base.py", *seed]),
        ("train_first", ["train_policy.py", *seed, "--policy", FIRST_POLICY]),
        ("fit_monitor", ["fit_monitor.py", *seed]),
    ]
    # COLLECTION_METHODS lists failure_monitor before random_time, which copies its takeovers.
    plan += [collect_stage(method) for method in COLLECTION_METHODS]
    plan.append((f"continue_{NO_NEW_DATA}", ["continue_policy.py", *seed]))
    plan += [continue_stage(method) for method in COLLECTION_METHODS]
    policies = [NO_NEW_DATA, *(collected_name(m, budget) for m in COLLECTION_METHODS)]
    plan += [evaluate_stage(policy) for policy in policies]
    # The added methods run after the planned ones, so the planned stages keep their order.
    for method in ADDED_METHODS:
        plan += [
            collect_stage(method),
            continue_stage(method),
            evaluate_stage(collected_name(method, budget)),
        ]
    return plan


def keep_awake(on: bool) -> None:
    """Ask Windows not to sleep while the run is going, or withdraw the request."""
    if sys.platform == "win32":
        flags = _ES_CONTINUOUS | (_ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


def run_stage(study_seed: int, name: str, command: list[str]) -> None:
    """Run one stage, trying again after a pause if it fails; exits the run if it keeps failing."""
    logs = run_dir(study_seed) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    label = f"seed {study_seed} {name}"
    for attempt in range(1, _TRIES + 1):
        free = shutil.disk_usage(RUNS).free
        if free < _MIN_FREE_BYTES:
            sys.exit(f"{label}: not started, only {free / 1024**3:.1f} GB free on the drive")
        started = time.perf_counter()
        print(f"{label}: running", flush=True)
        with open(logs / f"{name}.log", "a", encoding="utf-8") as log:
            completed = subprocess.run(
                [sys.executable, str(SCRIPTS / command[0]), *command[1:]],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode == 0:
            print(f"{label}: done in {time.perf_counter() - started:.0f} s", flush=True)
            return
        print(f"{label}: failed (exit {completed.returncode}), try {attempt}", flush=True)
        if attempt < _TRIES:
            time.sleep(_PAUSE_BETWEEN_TRIES_S)
    sys.exit(f"{label} failed {_TRIES} times; see {logs / f'{name}.log'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seeds", type=int, nargs="+", required=True)
    parser.add_argument(
        "--budgets", type=int, nargs="+", required=True, help="expert steps per method"
    )
    parser.add_argument("--dry-run", action="store_true", help="list the stages and stop")
    args = parser.parse_args()

    plan = [
        (study_seed, name, command)
        for budget in args.budgets
        for study_seed in args.study_seeds
        for name, command in stages(study_seed, budget)
    ]
    if args.dry_run:
        for study_seed, name, command in plan:
            print(f"seed {study_seed} {name}: {' '.join(command)}")
        return

    RUNS.mkdir(exist_ok=True)
    keep_awake(True)
    try:
        for study_seed, name, command in plan:
            run_stage(study_seed, name, command)
    finally:
        keep_awake(False)


if __name__ == "__main__":
    main()
