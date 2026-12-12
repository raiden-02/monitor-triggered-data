"""Scoring again: the recorded score prefix, its continuation by computed scores, and the check
that attempts start alike."""

from __future__ import annotations

import numpy as np
import pytest

from mtd.rescore import check_same_start, joined_score, score_prefix


def test_score_prefix_stops_at_the_first_missing_step():
    nan = np.nan
    np.testing.assert_array_equal(score_prefix(np.array([1.0, 2.0, nan, nan])), [1.0, 2.0])
    np.testing.assert_array_equal(score_prefix(np.array([1.0, 2.0])), [1.0, 2.0])
    assert score_prefix(np.array([nan, nan])).size == 0
    with pytest.raises(ValueError, match="resumes"):
        score_prefix(np.array([1.0, nan, 2.0]))


def test_joined_score_keeps_recorded_values_and_checks_the_overlap():
    recorded = np.array([1.0, 2.0, 3.0], np.float32)
    series, difference = joined_score(recorded, np.array([1.0, 2.0002, 3.0, 4.0, 5.0]))
    np.testing.assert_array_equal(series, [1.0, 2.0, 3.0, 4.0, 5.0])  # recorded 2.0 kept
    assert difference == pytest.approx(1e-4)
    series, _ = joined_score(recorded, np.array([1.0, 2.0]))  # nothing past the recording
    np.testing.assert_array_equal(series, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="differs from the recorded one"):
        joined_score(recorded, np.array([1.0, 2.01, 3.0, 4.0]))


def test_same_start_is_required_of_every_method():
    check_same_start({"whole": (1, {"a": 1}), "random_time": (1, {"a": 1})})
    with pytest.raises(ValueError, match="start differently"):
        check_same_start({"whole": (1, {"a": 1}), "random_time": (2, {"a": 1})})
    with pytest.raises(ValueError, match="start differently"):
        check_same_start({"whole": (1, {"a": 1}), "random_time": (1, {"a": 2})})
