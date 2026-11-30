"""What the study scripts share: the settings file, where run files go, and the condition lists.

Layout of one study seed's files:

    runs/<study_seed>/base.hdf5, base.json            expert attempts in the training look
    runs/<study_seed>/policies/<name>/policy.pt       a trained policy and its loss log
    runs/<study_seed>/policies/<name>/monitor.pt      the monitor fitted on that policy's features
    runs/<study_seed>/policies/<name>/eval_*.json     evaluation results
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from mtd.looks import FAMILIES
from mtd.seeds import TRAINING, Condition, evaluation_conditions, stage_conditions

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "study.yaml"
RUNS = ROOT / "runs"
OUTPUTS = ROOT / "outputs"

# Condition lists the evaluation script can run.
CONDITION_SETS: tuple[str, ...] = ("test_reduced", "test_full", "collect_looks")

# The GPU counts as busy while other programs use more than this share of its memory or compute.
_GPU_BUSY_SHARE = 0.5
_GPU_POLL_SECONDS = 60


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    """The study settings (`configs/study.yaml`)."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run_dir(study_seed: int) -> Path:
    """Folder for one study seed's run files."""
    return RUNS / str(study_seed)


def policy_dir(study_seed: int, name: str) -> Path:
    """Folder for one trained policy and everything measured on it."""
    return run_dir(study_seed) / "policies" / name


def calibration_conditions(config: dict[str, Any], study_seed: int) -> list[Condition]:
    """Training-look conditions on which the monitor's threshold is set."""
    count = config["monitor"]["calibration_attempts"]
    return stage_conditions(study_seed, "calibration", [(TRAINING, count)])


def condition_set(config: dict[str, Any], study_seed: int, name: str) -> list[Condition]:
    """One of `CONDITION_SETS`.

    test_reduced, test_full: the fixed test list (`configs/study.yaml` test sizes).
    collect_looks: unfamiliar looks from the collect split, per family, on calibration-stage
        seeds after the calibration conditions, to watch the monitor on looks the test never uses.
    """
    if name == "test_reduced":
        sizes = config["test"]["reduced"]
        return evaluation_conditions(sizes["training_look"], sizes["per_family"])
    if name == "test_full":
        sizes = config["test"]["full"]
        return evaluation_conditions(sizes["training_look"], sizes["per_family"])
    if name == "collect_looks":
        calibration = config["monitor"]["calibration_attempts"]
        per_family = config["monitor"]["collect_per_family"]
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
