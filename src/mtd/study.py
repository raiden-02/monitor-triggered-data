"""What the study scripts share: the settings file, where run files go, and the condition lists.

Layout of one study seed's files:

    runs/<study_seed>/base.hdf5, base.json            expert attempts in the training look
    runs/<study_seed>/policies/<name>/policy.pt       a trained policy and its loss log
    runs/<study_seed>/policies/<name>/eval_*.json     evaluation results
    runs/<study_seed>/policies/first/monitor_<kind>.pt the monitor fitted on the first policy's
                                                      features, at its novelty or failure threshold
    runs/<study_seed>/collect/<method>_<budget>.*     one collection run: data and summary
    runs/<study_seed>/policies/<method>_<budget>/     the first policy continued on base + that data
    runs/<study_seed>/policies/no_new_data/           the first policy continued on base data only

runs/ is not kept in the repository: it is tens of gigabytes. records/ is: copy_records.py copies
the .json files of runs/ there, at the same paths, and they are all that report_seed.py reads.
The path helpers below take the folder they start from, `RUNS` or `RECORDS`.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from mtd.looks import FAMILIES
from mtd.seeds import TRAINING, Condition, evaluation_conditions, stage_conditions

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "study.yaml"
RUNS = ROOT / "runs"
RECORDS = ROOT / "records"
OUTPUTS = ROOT / "outputs"
FIGURES = ROOT / "docs" / "figures"

# Condition lists the evaluation script can run.
CONDITION_SETS: tuple[str, ...] = ("test_reduced", "test_full", "collect_looks")

# Design decisions were made while looking at this seed, so it is never part of a reported
# comparison (protocol section 5).
PILOT_SEED = 0
# The study's first policy: the one every collection method runs and every continued policy
# starts from.
FIRST_POLICY = "first"
# The continued policy trained on base data alone, the reference every method is compared with.
NO_NEW_DATA = "no_new_data"
THRESHOLD_KINDS: tuple[str, ...] = ("novelty", "failure")

# One simulator process holds a few GB of memory, which limits how many can run at once.
MAX_WORKERS = 4

# The GPU counts as busy while other programs use more than this share of its memory or compute.
_GPU_BUSY_SHARE = 0.5
_GPU_POLL_SECONDS = 60


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    """The study settings (`configs/study.yaml`)."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run_dir(study_seed: int, root: Path = RUNS) -> Path:
    """Folder for one study seed's run files."""
    return root / str(study_seed)


def policy_dir(study_seed: int, name: str, root: Path = RUNS) -> Path:
    """Folder for one trained policy and everything measured on it."""
    return run_dir(study_seed, root) / "policies" / name


def calibration_conditions(config: dict[str, Any], study_seed: int) -> list[Condition]:
    """Training-look conditions on which the novelty threshold is set."""
    count = config["monitor"]["novelty"]["attempts"]
    return stage_conditions(study_seed, "calibration", [(TRAINING, count)])


def monitor_path(study_seed: int, kind: str) -> Path:
    """The first policy's monitor at its novelty or failure threshold."""
    if kind not in THRESHOLD_KINDS:
        raise ValueError(f"unknown threshold kind {kind!r}, expected one of {THRESHOLD_KINDS}")
    return policy_dir(study_seed, FIRST_POLICY) / f"monitor_{kind}.pt"


def collect_dir(study_seed: int, root: Path = RUNS) -> Path:
    """Folder for one study seed's collection runs."""
    return run_dir(study_seed, root) / "collect"


def collected_name(method: str, budget: int) -> str:
    """Name of one collection run, and of the policy continued on its data."""
    return f"{method}_{budget}"


def report_path(study_seeds: Sequence[int], budget: int) -> Path:
    """Where the report of one budget over some study seeds goes, without a file ending."""
    if list(study_seeds) == [PILOT_SEED]:
        name = "pilot"
    elif len(study_seeds) == 1:
        name = f"seed{study_seeds[0]}"
    else:
        name = "seeds" + "-".join(map(str, study_seeds))
    return OUTPUTS / f"{name}_budget{budget}"


def condition_set(config: dict[str, Any], study_seed: int, name: str) -> list[Condition]:
    """One of `CONDITION_SETS`.

    test_reduced, test_full: the fixed test list (`configs/study.yaml` test sizes).
    collect_looks: unfamiliar looks from the collect split, per family, on calibration-stage
        seeds after the novelty conditions: the attempts the failure threshold is set on.
    """
    if name == "test_reduced":
        sizes = config["test"]["reduced"]
        return evaluation_conditions(sizes["training_look"], sizes["per_family"])
    if name == "test_full":
        sizes = config["test"]["full"]
        return evaluation_conditions(sizes["training_look"], sizes["per_family"])
    if name == "collect_looks":
        calibration = config["monitor"]["novelty"]["attempts"]
        per_family = config["monitor"]["failure"]["per_family"]
        groups = [(TRAINING, calibration), *((family, per_family) for family in FAMILIES)]
        return stage_conditions(study_seed, "calibration", groups)[calibration:]
    raise ValueError(f"unknown condition set {name!r}, expected one of {CONDITION_SETS}")


def gpu_busy_share() -> float:
    """The larger of the GPU's memory share in use and its compute utilisation, from nvidia-smi."""
    output = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    used, total, utilisation = (float(v) for v in output.splitlines()[0].split(","))
    return max(used / total, utilisation / 100.0)


def wait_for_free_gpu() -> None:
    """Block while other programs use more than half of the GPU, saying so once a minute."""
    while (share := gpu_busy_share()) > _GPU_BUSY_SHARE:
        print(
            f"GPU {share:.0%} busy with other programs; waiting {_GPU_POLL_SECONDS} s", flush=True
        )
        time.sleep(_GPU_POLL_SECONDS)
