"""Print how often the confirming run would confirm a lead, if new seeds behave like stored ones.

The confirming run (protocol section "A confirming run, planned before it is run") calls a lead
confirmed when report_seed.py gives the verdict "higher" for both of its intervals on five new
seeds. This script asks: if the new seeds
were drawn with replacement from the stored seeds, how often would that happen? It goes through
every such draw once, with its seeds in ascending order, computes both intervals as
report_seed.py does, and adds up the probabilities of the draws that read "higher".

The answer is likely too high. It takes the lead seen in the stored seeds as the true one, and
new seeds can differ from the stored ones by more than the stored ones differ from each other.

Reads the test results under records/ (or --runs) and writes nothing.

    uv run python scripts/confirmation_chance.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mtd.labels import one_line_name
from mtd.records import read_outcomes
from mtd.seeds import TRAINING
from mtd.stats import paired_difference, seed_draws
from mtd.study import RECORDS, ROOT, collected_name, policy_dir

# The two comparisons the confirming run reads, as (a, b) for "a minus b".
CONFIRMING: tuple[tuple[str, str], ...] = (
    ("failure_restart", "whole"),
    ("novelty_monitor", "whole"),
)
HIGHER = "higher"


def unfamiliar_outcomes(runs: Path, study_seeds: list[int], policy: str) -> np.ndarray:
    """Pass or fail of one policy on the unfamiliar-look test attempts, shape (seeds, attempts)."""
    rows = []
    for study_seed in study_seeds:
        tested = read_outcomes(policy_dir(study_seed, policy, runs))
        rows.append(tested.passed[np.array(tested.families) != TRAINING])
    return np.stack(rows)


def chances(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Chance that each interval, and both, read "higher" for a minus b over every seed draw."""
    total = {"planned": 0.0, "shared": 0.0, "both": 0.0}
    for chosen, chance in seed_draws(len(a)):
        drawn = list(chosen)
        planned = paired_difference(a[drawn], b[drawn]).verdict == HIGHER
        shared = paired_difference(a[drawn], b[drawn], shared_attempts=True).verdict == HIGHER
        total["planned"] += chance * planned
        total["shared"] += chance * shared
        total["both"] += chance * (planned and shared)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--budget", type=int, default=8000, help="expert steps per method")
    parser.add_argument(
        "--runs",
        type=Path,
        default=RECORDS,
        help="folder to read test results from: records (default) or runs; a relative path is "
        "taken from the repository root",
    )
    args = parser.parse_args()
    runs = ROOT / args.runs  # an absolute path stays as it is

    print(
        f"Seeds {args.study_seeds} at {args.budget} expert steps: chance that a draw of "
        f'{len(args.study_seeds)} of them reads "{HIGHER}"'
    )
    print(f"{'':<52}{'planned':>9}{'shared':>9}{'both':>9}")
    for a, b in CONFIRMING:
        outcomes = {
            method: unfamiliar_outcomes(runs, args.study_seeds, collected_name(method, args.budget))
            for method in (a, b)
        }
        row = chances(outcomes[a], outcomes[b])
        name = f"{one_line_name(a)} minus {one_line_name(b)}"
        print(f"{name:<52}{row['planned']:>9.2f}{row['shared']:>9.2f}{row['both']:>9.2f}")


if __name__ == "__main__":
    main()
