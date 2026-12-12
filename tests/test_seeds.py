"""Seed ranges never overlap, random streams stay apart, and the test list is fixed."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise

import pytest

from mtd.looks import FAMILIES, Look
from mtd.seeds import (
    EXPERT_NOISE_STREAM,
    LOOK_STREAM,
    MAX_STUDY_SEEDS,
    RANDOM_TIME_STREAM,
    SENSOR_NOISE_STREAM,
    STAGE_SIZE,
    STAGES,
    TEST_SEED_START,
    TRAINING,
    evaluation_conditions,
    stage_conditions,
    stage_seed,
)
from mtd.study import (
    OUTPUTS,
    PILOT_SEED,
    calibration_conditions,
    condition_set,
    load_config,
    report_path,
)


def test_stage_ranges_never_overlap_and_stay_below_the_test_seeds():
    ranges = []
    for study_seed in (0, 1, 2, MAX_STUDY_SEEDS - 1):
        for stage in STAGES:
            first = stage_seed(study_seed, stage, 0)
            last = stage_seed(study_seed, stage, STAGE_SIZE - 1)
            ranges.append((first, last))
    ranges.sort()
    for (_, last), (next_first, _) in pairwise(ranges):
        assert last < next_first
    assert ranges[-1][1] < TEST_SEED_START
    assert min(c.seed for c in evaluation_conditions(1, 1)) >= TEST_SEED_START


@pytest.mark.parametrize(
    ("study_seed", "stage", "index"),
    [(-1, "base", 0), (MAX_STUDY_SEEDS, "base", 0), (0, "test", 0), (0, "base", STAGE_SIZE)],
)
def test_stage_seed_rejects_values_outside_its_block(study_seed, stage, index):
    with pytest.raises(ValueError):
        stage_seed(study_seed, stage, index)


def test_full_test_list_has_the_protocol_shape():
    conditions = evaluation_conditions(training_look=200, per_family=40)
    counts = Counter(c.family for c in conditions)
    assert counts == {TRAINING: 200, **dict.fromkeys(FAMILIES, 40)}
    assert len({c.seed for c in conditions}) == 400
    assert all(c.look == Look.training() for c in conditions if c.family == TRAINING)
    assert all(c.look != Look.training() for c in conditions if c.family != TRAINING)


def test_test_list_is_fixed_and_the_reduced_list_is_part_of_it():
    full = evaluation_conditions(training_look=200, per_family=40)
    assert full == evaluation_conditions(training_look=200, per_family=40)
    reduced = evaluation_conditions(training_look=50, per_family=10)
    assert set(reduced) <= set(full)
    assert Counter(c.family for c in reduced) == {TRAINING: 50, **dict.fromkeys(FAMILIES, 10)}


def test_unfamiliar_test_looks_differ_from_each_other():
    conditions = evaluation_conditions(training_look=0, per_family=40)
    assert len({c.look.look_id() for c in conditions}) == len(conditions)


def test_stage_conditions_use_their_own_seeds():
    groups = [(TRAINING, 5), ("lighting", 3)]
    first = stage_conditions(0, "collect", groups)
    assert [c.seed for c in first] == [stage_seed(0, "collect", i) for i in range(8)]
    assert [c.family for c in first] == [TRAINING] * 5 + ["lighting"] * 3
    assert {c.seed for c in stage_conditions(1, "collect", groups)}.isdisjoint(
        c.seed for c in first
    )


def test_study_condition_sets_do_not_share_seeds():
    config = load_config()
    calibration = {c.seed for c in calibration_conditions(config, 0)}
    collect = condition_set(config, 0, "collect_looks")
    test = {c.seed for c in condition_set(config, 0, "test_full")}
    assert len(calibration) == config["monitor"]["novelty"]["attempts"]
    assert Counter(c.family for c in collect) == dict.fromkeys(
        FAMILIES, config["monitor"]["failure"]["per_family"]
    )
    collect_seeds = {c.seed for c in collect}
    assert calibration.isdisjoint(collect_seeds)
    assert test.isdisjoint(calibration | collect_seeds)


def test_report_names_tell_the_pilot_one_seed_and_several_seeds_apart():
    assert report_path([PILOT_SEED], 4000) == OUTPUTS / "pilot_budget4000"
    assert report_path([2], 4000) == OUTPUTS / "seed2_budget4000"
    assert report_path([1, 2, 3], 8000) == OUTPUTS / "seeds1-2-3_budget8000"


def test_random_stream_separators_differ():
    streams = [LOOK_STREAM, SENSOR_NOISE_STREAM, EXPERT_NOISE_STREAM, RANDOM_TIME_STREAM]
    assert len(set(streams)) == len(streams)
