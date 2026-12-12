"""Record the base data: scripted-expert attempts in the training look, successful ones only.

Seeds are tried in order from the study seed's base block. Attempts that fail are discarded and
counted. Writes runs/<study_seed>/base.hdf5 and base.json; does nothing if base.json exists.

    uv run python scripts/collect_base.py --study-seed 1
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

from mtd.dataset import Attempt, DatasetReader, DatasetWriter
from mtd.env import ArmEnv
from mtd.looks import Look
from mtd.rollout import run_attempt
from mtd.seeds import stage_seed
from mtd.study import load_config, run_dir

_worker: dict = {}


def _start_worker(task: str, horizon: int) -> None:
    _worker["env"] = ArmEnv(task, horizon)


def _expert_attempt(seed: int, noise_std: float) -> Attempt:
    return run_attempt(
        _worker["env"], seed, Look.training(), method="base", expert_noise_std=noise_std
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seed", type=int, required=True)
    args = parser.parse_args()
    config = load_config()
    base = config["base"]

    out = run_dir(args.study_seed)
    summary_path = out / "base.json"
    if summary_path.exists():
        print(f"{summary_path} exists; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    partial_path = out / "base.hdf5.part"
    partial_path.unlink(missing_ok=True)

    started = time.perf_counter()
    target, tried, discarded, steps = base["successful_attempts"], 0, 0, 0
    run = partial(_expert_attempt, noise_std=base["expert_noise_std"])
    with (
        ProcessPoolExecutor(
            max_workers=config["workers"],
            mp_context=get_context("spawn"),
            initializer=_start_worker,
            initargs=(config["task"], config["horizon"]),
        ) as pool,
        DatasetWriter(partial_path, f"base-s{args.study_seed}", {"base": base}) as writer,
    ):
        kept = 0
        while kept < target and tried < base["max_tries"]:
            batch = range(tried, min(tried + target - kept, base["max_tries"]))
            seeds = [stage_seed(args.study_seed, "base", i) for i in batch]
            for attempt in pool.map(run, seeds):
                tried += 1
                if not attempt.info.success:
                    discarded += 1
                elif kept < target:
                    writer.add(attempt)
                    kept += 1
                    steps += len(attempt.actor)
            print(f"tried {tried}, kept {kept}, discarded {discarded}", flush=True)

    with DatasetReader(partial_path) as reader:
        expert_steps = reader.expert_step_count()
    final_path = out / "base.hdf5"
    partial_path.replace(final_path)
    summary = {
        "attempts_tried": tried,
        "attempts_kept": kept,
        "attempts_discarded": discarded,
        "steps_recorded": steps,
        "expert_steps": expert_steps,
        "file_bytes": final_path.stat().st_size,
        "expert_noise_std": base["expert_noise_std"],
        "seconds": round(time.perf_counter() - started, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
