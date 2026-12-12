"""Starting conditions: which seeds and looks each stage of the study uses.

A seed fixes where the object starts (`ArmEnv.reset`), the sensor noise, the expert's noise and
the policy's sampling noise. Every stage gets its own block of seeds so that no starting
condition is ever shared between base data, monitor calibration, collection and testing:

    seed = study_seed * STUDY_BLOCK + stage offset + index        (base, calibration, collect)
    seed = TEST_SEED_START + index                                (test, same for every study seed)

Test seeds start above every study block, so they never meet a study seed's own seeds. The test
looks are drawn from fixed streams too, which makes the test list identical for every policy and
every study seed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mtd.looks import FAMILIES, Look, sample_look

TRAINING = "training"  # family name of conditions in the training look

STAGES: tuple[str, ...] = ("base", "calibration", "collect")
STAGE_SIZE = 250_000  # seeds available to one stage of one study seed
STUDY_BLOCK = STAGE_SIZE * len(STAGES)
MAX_STUDY_SEEDS = 1_000
TEST_SEED_START = STUDY_BLOCK * MAX_STUDY_SEEDS
TEST_SIZE_LIMIT = 100_000

# Separators of the random streams drawn from a condition's seed. Each stream is seeded with the
# seed and its separator together, which keeps it apart from the other streams and from those
# seeded with the seed alone (the object's starting place, the policy's sampling). The values must
# differ from each other. Whether a separator comes before or after the seed in its
# `default_rng([...])` call is part of the recorded runs and must not change.
LOOK_STREAM = 0x100C  # the look of a condition (`condition_look`)
SENSOR_NOISE_STREAM = 0x5E7502  # sensor noise (`mtd.env.ArmEnv.reset`)
EXPERT_NOISE_STREAM = 0xE4E7  # the expert's movement noise (`mtd.rollout.make_expert`)
RANDOM_TIME_STREAM = 0x7A4E  # the random-time takeover (`mtd.collect.RandomTimeTakeover`)


@dataclass(frozen=True)
class Condition:
    """One starting condition: the seed and the look an attempt starts from."""

    seed: int
    family: str  # `TRAINING` or one of `mtd.looks.FAMILIES`
    look: Look

    def to_dict(self) -> dict:
        """Plain dict for JSON files."""
        return {"seed": self.seed, "family": self.family, "look": self.look.to_dict()}


def stage_seed(study_seed: int, stage: str, index: int) -> int:
    """The `index`-th seed of `stage` for one study seed."""
    if not 0 <= study_seed < MAX_STUDY_SEEDS:
        raise ValueError(f"study seed must be in [0, {MAX_STUDY_SEEDS})")
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}, expected one of {STAGES}")
    if not 0 <= index < STAGE_SIZE:
        raise ValueError(f"index must be in [0, {STAGE_SIZE})")
    return study_seed * STUDY_BLOCK + STAGES.index(stage) * STAGE_SIZE + index


def condition_look(seed: int, family: str, split: str) -> Look:
    """The look of a condition: the training look, or one drawn for `family` from `split`."""
    if family == TRAINING:
        return Look.training()
    return sample_look(family, split, np.random.default_rng([LOOK_STREAM, seed]))


def grouped_conditions(
    seeds: Sequence[int], groups: Sequence[tuple[str, int]], split: str
) -> list[Condition]:
    """Conditions in consecutive groups, e.g. 50 in the training look then 10 per family.

    `seeds` is consumed in order; `groups` lists (family, count).
    """
    needed = sum(count for _, count in groups)
    if needed > len(seeds):
        raise ValueError(f"{needed} conditions requested from {len(seeds)} seeds")
    conditions, position = [], 0
    for family, count in groups:
        for seed in seeds[position : position + count]:
            conditions.append(Condition(seed, family, condition_look(seed, family, split)))
        position += count
    return conditions


def evaluation_conditions(training_look: int, per_family: int) -> list[Condition]:
    """The test list: `training_look` conditions in the training look, then `per_family` for
    each look family, unfamiliar looks from the `test` split.

    Each group always starts at the same seeds, so a smaller list is the first part of every
    group of a larger one: a reduced test set is a subset of the full test set.
    """
    if max(training_look, per_family) > TEST_SIZE_LIMIT:
        raise ValueError(f"at most {TEST_SIZE_LIMIT} test conditions per group")
    conditions = []
    for group, (family, count) in enumerate(
        [(TRAINING, training_look), *((f, per_family) for f in FAMILIES)]
    ):
        start = TEST_SEED_START + group * TEST_SIZE_LIMIT
        seeds = range(start, start + count)
        conditions += grouped_conditions(seeds, [(family, count)], "test")
    return conditions


def stage_conditions(
    study_seed: int, stage: str, groups: Sequence[tuple[str, int]], split: str = "collect"
) -> list[Condition]:
    """Conditions for one stage of one study seed, in consecutive groups of (family, count)."""
    total = sum(count for _, count in groups)
    seeds = [stage_seed(study_seed, stage, i) for i in range(total)]
    return grouped_conditions(seeds, groups, split)
