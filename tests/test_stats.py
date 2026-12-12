"""Bootstrap and Wilson confidence intervals for success rates and paired differences."""

import numpy as np
import pytest

from mtd.stats import (
    NO_DIFFERENCE,
    paired_difference,
    seed_draws,
    success_rate,
    wilson_interval,
)

SEEDS = 5
ATTEMPTS = 200


def paired_methods(
    rng: np.random.Generator, rate_b: np.ndarray, gain: float | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Two methods on the same test attempts, with per-attempt success chances.

    Attempt i succeeds for method b with chance rate_b[i] and for method a with chance
    rate_b[i] + gain. One shared random draw per (seed, attempt) decides both, so an attempt
    that method b solves is also solved by method a: the methods are strongly paired, as two
    policies facing the same hard or easy starting condition are.
    """
    draw = rng.random((SEEDS, ATTEMPTS))
    return draw < rate_b + gain, draw < rate_b


def unpaired_difference(a: np.ndarray, b: np.ndarray, seed: int, resamples: int) -> np.ndarray:
    """95 percent interval that resamples each method on its own, ignoring the pairing."""
    rng = np.random.default_rng(seed)

    def resampled_means(values: np.ndarray) -> np.ndarray:
        seed_idx = rng.integers(0, SEEDS, size=(resamples, SEEDS, 1))
        attempt_idx = rng.integers(0, ATTEMPTS, size=(resamples, SEEDS, ATTEMPTS))
        return values[seed_idx, attempt_idx].mean(axis=(1, 2))

    diffs = resampled_means(a.astype(float)) - resampled_means(b.astype(float))
    return np.percentile(diffs, [2.5, 97.5])


def test_identical_methods_give_an_interval_that_includes_zero():
    outcomes = np.random.default_rng(0).random((SEEDS, ATTEMPTS)) < 0.6
    result = paired_difference(outcomes, outcomes.copy())
    assert result.estimate == 0.0
    assert result.low <= 0.0 <= result.high
    assert result.verdict == NO_DIFFERENCE


def test_methods_with_the_same_chances_give_no_difference():
    rng = np.random.default_rng(1)
    a = rng.random((SEEDS, ATTEMPTS)) < 0.5
    b = rng.random((SEEDS, ATTEMPTS)) < 0.5
    result = paired_difference(a, b)
    print(f"same chances: {result}")
    assert result.verdict == NO_DIFFERENCE


def test_a_clear_difference_excludes_zero():
    rng = np.random.default_rng(2)
    a, b = paired_methods(rng, rate_b=np.full(ATTEMPTS, 0.4), gain=0.2)
    higher = paired_difference(a, b)
    lower = paired_difference(b, a)
    print(f"clear difference: {higher}")
    assert higher.low > 0 and higher.verdict == "higher"
    assert lower.high < 0 and lower.verdict == "lower"
    assert lower.estimate == pytest.approx(-higher.estimate)


def test_pairing_gives_a_narrower_interval_than_ignoring_it():
    rng = np.random.default_rng(3)
    # Starting conditions range from nearly always solved to nearly never solved.
    rate_b = np.linspace(0.05, 0.9, ATTEMPTS)
    a, b = paired_methods(rng, rate_b, gain=0.05)
    paired = paired_difference(a, b, seed=0, resamples=2000)
    unpaired_low, unpaired_high = unpaired_difference(a, b, seed=0, resamples=2000)
    paired_width = paired.high - paired.low
    unpaired_width = unpaired_high - unpaired_low
    print(f"interval width: paired {paired_width:.4f}, unpaired {unpaired_width:.4f}")
    assert paired_width < 0.6 * unpaired_width


def test_interval_covers_the_true_difference_about_95_percent_of_the_time():
    """Repeat a study with a known true difference many times and count how often it is covered.

    Each simulated study has its own starting conditions and a gain that varies a little from
    seed to seed (spread 0.02), as retraining with another seed does. 150 studies give a
    coverage estimate with a standard error of about 1.8 points around 95, so 88 to 99.5
    percent is accepted.
    """
    rng = np.random.default_rng(4)
    true_gain = 0.08
    studies = 150
    covered = 0
    for study in range(studies):
        rate_b = rng.uniform(0.1, 0.7, ATTEMPTS)
        seed_gains = true_gain + 0.02 * rng.normal(size=(SEEDS, 1))
        a, b = paired_methods(rng, rate_b, gain=seed_gains)
        result = paired_difference(a, b, seed=study, resamples=1000)
        covered += result.low <= true_gain <= result.high
    coverage = covered / studies
    print(f"coverage of the true difference: {coverage:.3f} over {studies} studies")
    assert 0.88 <= coverage <= 0.995


def test_bootstrap_is_repeatable_from_its_seed():
    rng = np.random.default_rng(5)
    a, b = paired_methods(rng, rate_b=np.full(ATTEMPTS, 0.5), gain=0.05)
    assert paired_difference(a, b, seed=11) == paired_difference(a, b, seed=11)
    # Few resamples, so two bootstrap seeds visibly move the interval ends.
    first = paired_difference(a, b, seed=11, resamples=50)
    assert first != paired_difference(a, b, seed=12, resamples=50)


@pytest.mark.parametrize("value", [True, False])
def test_all_successes_or_all_failures(value):
    outcomes = np.full((SEEDS, ATTEMPTS), value)
    rate = success_rate(outcomes)
    assert rate.estimate == rate.low == rate.high == float(value)
    same = paired_difference(outcomes, outcomes)
    assert (same.estimate, same.low, same.high, same.verdict) == (0.0, 0.0, 0.0, NO_DIFFERENCE)
    opposite = paired_difference(outcomes, ~outcomes)
    assert opposite.verdict == ("higher" if value else "lower")


@pytest.mark.parametrize("chance", [0.2, 0.5, 0.8])
def test_success_rate_interval_contains_the_estimate(chance):
    outcomes = np.random.default_rng(6).random((SEEDS, ATTEMPTS)) < chance
    rate = success_rate(outcomes, resamples=2000)
    assert rate.estimate == outcomes.mean()
    assert rate.low < rate.estimate < rate.high


def test_wilson_interval_known_values():
    # Reference values from the Wilson formula with z = 1.959964.
    rate = wilson_interval(8, 10)
    assert rate.estimate == 0.8
    assert rate.low == pytest.approx(0.4902, abs=1e-4)
    assert rate.high == pytest.approx(0.9433, abs=1e-4)


def test_wilson_interval_edges_stay_inside_zero_one_with_width():
    none = wilson_interval(0, 50)
    every = wilson_interval(50, 50)
    assert none.low == 0.0 and 0.0 < none.high < 0.1
    assert every.high == 1.0 and 0.9 < every.low < 1.0
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_paired_difference_rejects_non_boolean_and_mismatched_inputs():
    with pytest.raises(TypeError):
        paired_difference(np.ones((2, 3)), np.ones((2, 3)))
    with pytest.raises(ValueError):
        paired_difference(np.ones((2, 3), bool), np.ones((2, 4), bool))


def test_shared_attempts_widen_the_interval_when_seeds_agree_on_the_conditions():
    # The same 30 of 200 conditions separate the methods in every one of 5 seeds.
    a = np.zeros((5, 200), dtype=bool)
    a[:, :30] = True
    b = np.zeros_like(a)

    separate = paired_difference(a, b, seed=3)
    shared = paired_difference(a, b, seed=3, shared_attempts=True)

    assert shared.estimate == separate.estimate == pytest.approx(0.15)
    assert shared.high - shared.low > 1.5 * (separate.high - separate.low)


def test_shared_attempts_change_nothing_with_one_seed():
    rng = np.random.default_rng(4)
    a = rng.random((1, 120)) < 0.7
    b = rng.random((1, 120)) < 0.5

    assert paired_difference(a, b, seed=8, shared_attempts=True) == paired_difference(a, b, seed=8)


def test_seed_draws_cover_every_set_once_with_its_probability():
    draws = seed_draws(3)

    assert [chosen for chosen, _ in draws] == sorted({tuple(sorted(c)) for c, _ in draws})
    assert len(draws) == 10  # multisets of size 3 from 3 seeds
    chance = dict(draws)
    assert sum(chance.values()) == pytest.approx(1.0)
    assert chance[(0, 0, 0)] == pytest.approx(1 / 27)  # one order
    assert chance[(0, 0, 1)] == pytest.approx(3 / 27)  # three orders
    assert chance[(0, 1, 2)] == pytest.approx(6 / 27)  # six orders


def test_seed_draws_match_drawing_at_random():
    rng = np.random.default_rng(5)
    drawn = np.sort(rng.integers(0, 4, size=(200_000, 4)), axis=1)
    all_same = (drawn == drawn[:, :1]).all(axis=1).mean()

    chance = dict(seed_draws(4))

    assert sum(chance[(s,) * 4] for s in range(4)) == pytest.approx(all_same, abs=0.002)


def test_seed_draws_reject_no_seeds():
    with pytest.raises(ValueError):
        seed_draws(0)
