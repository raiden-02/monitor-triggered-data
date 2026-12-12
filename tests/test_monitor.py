"""The monitor on synthetic features.

Familiar features lie near a low-dimensional surface inside the D-dimensional space, as a
network's features of similar pictures do. Unfamiliar features are familiar ones moved off that
surface by `shift` (in units of one feature's spread), as a changed room moves the features.
"""

import numpy as np
import pytest
import torch
from scipy.stats import rankdata

from mtd.monitor import (
    FiringRule,
    RNDMonitor,
    failure_threshold,
    first_fire_step,
    fit,
    novelty_threshold,
    sustained_peak,
)

DIM = 256
LATENT_DIM = 16
FIT_EPOCHS = 10


class FeatureSource:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.mixing = self.rng.normal(size=(LATENT_DIM, DIM)) / np.sqrt(LATENT_DIM)
        self.off_surface = self.rng.normal(size=DIM)

    def sample(self, n: int, shift: float = 0.0) -> np.ndarray:
        latent = self.rng.normal(size=(n, LATENT_DIM))
        noise = 0.1 * self.rng.normal(size=(n, DIM))
        return (latent @ self.mixing + noise + shift * self.off_surface).astype(np.float32)


def roc_area(familiar: np.ndarray, unfamiliar: np.ndarray) -> float:
    """Chance that a random unfamiliar score is above a random familiar one (ties count half)."""
    ranks = rankdata(np.concatenate([familiar, unfamiliar]))
    n_unfamiliar = len(unfamiliar)
    rank_sum = ranks[len(familiar) :].sum()
    return float(
        (rank_sum - n_unfamiliar * (n_unfamiliar + 1) / 2) / (len(familiar) * n_unfamiliar)
    )


@pytest.fixture(scope="module")
def source() -> FeatureSource:
    return FeatureSource(seed=0)


@pytest.fixture(scope="module")
def monitor(source: FeatureSource) -> RNDMonitor:
    return fit(source.sample(3000), seed=0, epochs=FIT_EPOCHS)


def test_scores_rise_with_the_size_of_the_shift(source, monitor):
    shifts = [0.0, 0.1, 0.25, 0.5, 1.0]
    means = [monitor.score(source.sample(1000, shift)).mean() for shift in shifts]
    print("mean score per shift:", dict(zip(shifts, np.round(means, 5))))
    assert all(np.diff(means) > 0)


def test_roc_area_is_high_for_a_clear_shift_and_near_half_for_none(source, monitor):
    familiar = monitor.score(source.sample(2000))
    no_shift = roc_area(familiar, monitor.score(source.sample(2000)))
    clear_shift = roc_area(familiar, monitor.score(source.sample(2000, shift=0.5)))
    print(f"ROC area: no shift {no_shift:.4f}, shift 0.5 {clear_shift:.4f}")
    assert abs(no_shift - 0.5) < 0.05
    assert clear_shift > 0.95


def test_novelty_threshold_gives_about_five_percent_false_alarms_on_fresh_familiar_data(
    source, monitor
):
    threshold = novelty_threshold(monitor.score(source.sample(4000)), false_alarm_rate=0.05)
    false_alarms = float((monitor.score(source.sample(8000)) > threshold).mean())
    print(f"false-alarm rate on fresh familiar steps: {false_alarms:.4f}")
    # Sampling error of a 5 percent quantile from 4,000 scores is about 0.35 points.
    assert 0.035 < false_alarms < 0.065


def test_novelty_threshold_rejects_bad_input():
    with pytest.raises(ValueError):
        novelty_threshold(np.array([]), false_alarm_rate=0.05)
    with pytest.raises(ValueError):
        novelty_threshold(np.ones(10), false_alarm_rate=1.5)


def test_firing_rule_needs_consecutive_steps_above_the_threshold():
    rule = FiringRule(threshold=1.0, consecutive=3)
    scores = [2.0, 2.0, 0.5, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0, 2.0]
    fired = [rule.update(score) for score in scores]
    # A score equal to the threshold is not above it, so step 5 breaks the run too.
    assert fired == [False] * 8 + [True, True]


def test_firing_rule_reset_starts_a_new_count():
    rule = FiringRule(threshold=1.0)
    rule.update(2.0)
    rule.update(2.0)
    rule.reset()
    assert [rule.update(2.0) for _ in range(3)] == [False, False, True]


def test_save_and_load_round_trip(tmp_path, source, monitor):
    calibrated = monitor.with_threshold(0.01)
    path = tmp_path / "monitor.pt"
    calibrated.save(path)
    loaded = RNDMonitor.load(path)
    features = source.sample(200, shift=0.25)
    np.testing.assert_array_equal(loaded.score(features), calibrated.score(features))
    assert loaded.threshold == calibrated.threshold
    assert loaded.version == calibrated.version


def test_load_rejects_a_file_whose_weights_do_not_match_its_version(tmp_path, monitor):
    path = tmp_path / "monitor.pt"
    monitor.save(path)
    saved = torch.load(path, weights_only=True)
    saved["predictor"]["0.bias"] += 1.0
    torch.save(saved, path)
    with pytest.raises(ValueError, match="version"):
        RNDMonitor.load(path)


def test_version_names_weights_and_threshold(source, monitor):
    assert len(monitor.version) == 16
    assert monitor.with_threshold(0.01).version != monitor.version
    assert monitor.with_threshold(0.01).version != monitor.with_threshold(0.02).version
    features = source.sample(300)
    assert fit(features, seed=1, epochs=1).version != fit(features, seed=2, epochs=1).version


def test_same_seed_gives_the_same_monitor(source):
    features = source.sample(500)
    probe = source.sample(100, shift=0.25)
    first = fit(features, seed=7, epochs=2)
    second = fit(features, seed=7, epochs=2)
    np.testing.assert_array_equal(first.score(probe), second.score(probe))
    assert first.version == second.version
    assert fit(features, seed=8, epochs=2).version != first.version


def test_score_checks_the_feature_dimension(monitor):
    with pytest.raises(ValueError, match="D="):
        monitor.score(np.zeros((4, DIM + 1), dtype=np.float32))


def test_firing_rule_ignores_the_opening_steps():
    rule = FiringRule(threshold=1.0, consecutive=3, opening_steps=4)
    fired = [rule.update(2.0) for _ in range(8)]
    # Steps 0 to 3 are not consulted; the run of three starts at step 4.
    assert fired == [False] * 6 + [True, True]
    rule.reset()
    assert [rule.update(2.0) for _ in range(7)] == [False] * 6 + [True]


def test_sustained_peak_is_where_the_firing_rule_stops_firing():
    rng = np.random.default_rng(3)
    for _ in range(200):
        scores = rng.exponential(size=int(rng.integers(1, 40)))
        peak = sustained_peak(scores, consecutive=3, opening_steps=5)
        for threshold in (*rng.exponential(size=5), peak, np.nextafter(peak, -np.inf)):
            if not np.isfinite(threshold):
                continue
            rule = FiringRule(threshold, consecutive=3, opening_steps=5)
            fires = any(rule.update(s) for s in scores)
            assert fires == (threshold < peak)


def test_sustained_peak_of_a_short_attempt_never_fires():
    assert sustained_peak(np.ones(6), consecutive=3, opening_steps=4) == -np.inf


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ([0, 2, 2, 2, 0], 3),
        ([2, 2, 0, 2, 2, 0], -1),
        ([0, 0, 0], -1),
        ([2, 2, 2, 2], 2),
    ],
)
def test_first_fire_step_needs_three_steps_in_a_row(scores, expected):
    assert first_fire_step(np.array(scores, float), threshold=1.0, consecutive=3) == expected


def test_novelty_threshold_is_the_lowest_with_at_most_the_given_share_firing():
    peaks = np.arange(100.0)
    threshold = novelty_threshold(peaks, false_alarm_rate=0.05)
    assert np.mean(peaks > threshold) <= 0.05
    # One step lower, a sixth attempt would fire.
    assert np.mean(peaks > np.nextafter(threshold, -np.inf)) > 0.05
    assert threshold == 94.0


def test_novelty_threshold_counts_attempts_too_short_to_fire():
    peaks = np.array([-np.inf] * 10 + [1.0, 2.0])
    assert novelty_threshold(peaks, false_alarm_rate=0.1) == 1.0


def test_failure_threshold_maximises_balanced_accuracy():
    # Failures peak high, successes low, with one overlap on each side.
    peaks = np.array([1.0, 2.0, 3.0, 9.0, 4.0, 7.0, 8.0, 2.5])
    failed = np.array([False, False, False, False, True, True, True, True])
    result = failure_threshold(peaks, failed)
    assert result.threshold == 3.0
    # At 3: fires in 4, 7, 8 of the failures (not 2.5) and in 9 of the successes.
    assert result.sensitivity == 0.75 and result.specificity == 0.75
    assert result.balanced_accuracy == 0.75


def test_failure_threshold_breaks_ties_towards_the_higher_threshold():
    # Thresholds 1 and 2 both separate perfectly; the higher one is chosen.
    peaks = np.array([0.0, 1.0, 2.0, 3.0])
    failed = np.array([False, False, True, True])
    result = failure_threshold(peaks, failed)
    assert result.threshold == 1.0 and result.balanced_accuracy == 1.0
    tied = failure_threshold(np.array([0.0, 1.0, 5.0, 6.0]), np.array([True, False, True, False]))
    assert tied.threshold == 6.0 and tied.balanced_accuracy == 0.5


def test_failure_threshold_needs_both_outcomes():
    with pytest.raises(ValueError):
        failure_threshold(np.ones(4), np.ones(4, bool))
    with pytest.raises(ValueError):
        failure_threshold(np.ones(4), np.zeros(3, bool))
