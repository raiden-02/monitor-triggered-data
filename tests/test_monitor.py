"""The monitor on synthetic features.

Familiar features lie near a low-dimensional surface inside the D-dimensional space, as a
network's features of similar pictures do. Unfamiliar features are familiar ones moved off that
surface by `shift` (in units of one feature's spread), as a changed room moves the features.
"""

import numpy as np
import pytest
from scipy.stats import rankdata

from mtd.monitor import FiringRule, RNDMonitor, calibrate, fit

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


def test_calibration_gives_about_five_percent_false_alarms_on_fresh_familiar_data(source, monitor):
    threshold = calibrate(monitor.score(source.sample(4000)), false_alarm_rate=0.05)
    false_alarms = float((monitor.score(source.sample(8000)) > threshold).mean())
    print(f"false-alarm rate on fresh familiar steps: {false_alarms:.4f}")
    # Sampling error of a 5 percent quantile from 4,000 scores is about 0.35 points.
    assert 0.035 < false_alarms < 0.065


def test_calibrate_threshold_is_exceeded_by_at_most_the_given_share():
    scores = np.arange(100, dtype=float)
    threshold = calibrate(scores, false_alarm_rate=0.05)
    assert threshold == 94.0
    assert (scores > threshold).sum() == 5


def test_calibrate_rejects_bad_input():
    with pytest.raises(ValueError):
        calibrate(np.array([]))
    with pytest.raises(ValueError):
        calibrate(np.ones(10), false_alarm_rate=1.5)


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
    import torch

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
