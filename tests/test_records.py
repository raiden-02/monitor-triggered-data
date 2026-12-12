"""Reading stored test results, and the results page's counts checked against records/."""

from __future__ import annotations

import json
import re

import pytest

from mtd.labels import POLICY_NAMES, display_name
from mtd.records import TEST_RESULTS, read_outcomes, unfamiliar_count, unfamiliar_passed
from mtd.seeds import TRAINING
from mtd.study import NO_NEW_DATA, RECORDS, ROOT, collected_name, policy_dir

RESULTS_PAGE = ROOT / "docs" / "results.md"
COUNTS_LINE = re.compile(r"^Unfamiliar test attempts passed, of (\d+), for seeds ([\d, ]+):$")


def counts_table(section: str) -> tuple[int, list[int], dict[str, dict[int, list[int]]]]:
    """The first table of unfamiliar passes in one `## ` section of the results page: attempts
    per seed, the seeds, and per policy row name, per budget, the count in each seed."""
    text = RESULTS_PAGE.read_text(encoding="utf-8")
    body = text.split(f"\n## {section}\n", 1)[1].split("\n## ", 1)[0]
    lines = body.splitlines()
    start = next(i for i, line in enumerate(lines) if COUNTS_LINE.match(line))
    attempts, seeds = COUNTS_LINE.match(lines[start]).groups()
    header = [cell.strip() for cell in lines[start + 2].strip("|").split("|")]
    budgets = [int(cell.split()[0].replace(",", "")) for cell in header[1:]]
    rows = {}
    for line in lines[start + 4 :]:
        if not line.startswith("|"):
            break
        name, *cells = (cell.strip() for cell in line.strip("|").split("|"))
        rows[name] = {
            budget: [int(n) for n in cell.split(", ")]
            for budget, cell in zip(budgets, cells, strict=True)
        }
    return int(attempts), [int(s) for s in seeds.split(", ")], rows


@pytest.mark.parametrize(
    "section", ["The answer to the study question", "One method added after the first result"]
)
def test_unfamiliar_passes_on_the_results_page_match_the_records(section):
    attempts, seeds, rows = counts_table(section)
    policy_of_name = {display_name(policy): policy for policy in POLICY_NAMES}
    assert rows
    for name, by_budget in rows.items():
        policy = policy_of_name[name]
        for budget, counts in by_budget.items():
            folder = NO_NEW_DATA if policy == NO_NEW_DATA else collected_name(policy, budget)
            stored = [
                json.loads(
                    (policy_dir(seed, folder, RECORDS) / TEST_RESULTS).read_text(encoding="utf-8")
                )["conditions"]
                for seed in seeds
            ]
            assert [unfamiliar_count(c) for c in stored] == [attempts] * len(seeds)
            assert [unfamiliar_passed(c) for c in stored] == counts, (name, budget)


CONDITIONS = [
    {"seed": 7, "family": TRAINING, "success": True},
    {"seed": 8, "family": "surfaces", "success": True},
    {"seed": 9, "family": "camera", "success": False},
    {"seed": 10, "family": "camera", "success": True},
]


def test_unfamiliar_counts_leave_out_the_training_look():
    assert unfamiliar_count(CONDITIONS) == 3
    assert unfamiliar_passed(CONDITIONS) == 2


def test_outcomes_are_read_in_test_order(tmp_path):
    (tmp_path / TEST_RESULTS).write_text(json.dumps({"conditions": CONDITIONS}))
    outcomes = read_outcomes(tmp_path)
    assert outcomes.seeds == [7, 8, 9, 10]
    assert outcomes.families == [TRAINING, "surfaces", "camera", "camera"]
    assert outcomes.passed.dtype == bool
    assert outcomes.passed.tolist() == [True, True, False, True]
