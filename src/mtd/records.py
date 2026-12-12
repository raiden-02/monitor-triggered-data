"""Reading the small result files of a run: the pass or fail of every test attempt of a policy,
in `eval_test_full.json`.

evaluate_policy.py writes that file into each policy's folder, with one row per test attempt
under "conditions": the attempt's starting-condition seed, its kind of look ("family") and
whether it passed ("success"). records/ keeps a copy of these files, so the counts of the
results page can be checked without the run files. Nothing here loads the simulator, the policy
or the monitor, so reading a result stays quick.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mtd.seeds import TRAINING

# Every kind of look but the training look, taken together as one group.
UNFAMILIAR = "unfamiliar"
# A policy's results on the full test list, in its folder.
TEST_RESULTS = "eval_test_full.json"


@dataclass(frozen=True)
class Outcomes:
    """Every full-test attempt of one policy, in test order."""

    seeds: list[int]  # starting-condition seed
    families: list[str]  # kind of look
    passed: np.ndarray  # (attempts,) bool


def read_outcomes(policy_folder: Path) -> Outcomes:
    """The full-test outcomes stored in one policy's folder."""
    conditions = json.loads((policy_folder / TEST_RESULTS).read_text(encoding="utf-8"))[
        "conditions"
    ]
    return Outcomes(
        seeds=[c["seed"] for c in conditions],
        families=[c["family"] for c in conditions],
        passed=np.array([c["success"] for c in conditions], dtype=bool),
    )


def unfamiliar_count(conditions: Sequence[Mapping[str, Any]]) -> int:
    """Number of test attempts outside the training look, from an evaluation file's conditions."""
    return sum(c["family"] != TRAINING for c in conditions)


def unfamiliar_passed(conditions: Sequence[Mapping[str, Any]]) -> int:
    """Number of passed test attempts outside the training look."""
    return sum(bool(c["success"]) for c in conditions if c["family"] != TRAINING)
