"""The study's numbers: success rates and differences between methods, with 95 percent intervals.

The outcomes of one method are a boolean array of shape (seeds, attempts). `outcomes[s, i]` is
True when the policy the method trained in seed s succeeded on test attempt i. Test attempt i
starts from the same object position and look for every method and seed, so two methods can be
compared attempt by attempt ("paired").

Where the uncertainty comes from, and so what the bootstrap resamples:

1. Seeds. Each seed repeats the whole study (expert data, training, collection) with different
   random draws. A method can look good because of a lucky seed. Resampling seeds measures how
   much the result would move with other seeds.
2. Test attempts. The 200 starting conditions are a sample of all possible ones. A method can
   look good because the drawn conditions happened to suit it. Resampling attempts within each
   seed measures how much the result would move with other conditions.

The bootstrap repeats the study on the computer many times: draw seeds with replacement, then
for each drawn seed draw attempts with replacement, and recompute the number. The spread of the
recomputed numbers is the uncertainty. The 95 percent interval is the range between the 2.5th
and 97.5th percentile of the recomputed numbers ("percentile interval").

Two known limits of resampling at both levels, worth saying next to any result:
- A drawn seed's attempts already vary, and resampling attempts again inside it counts that
  variation a second time. When seeds agree closely the interval is therefore a little wider
  than needed (conservative).
- With only 3 to 5 seeds, the drawn seeds cannot show the full seed-to-seed spread. When seeds
  disagree strongly the interval is therefore too narrow. More seeds is the only real remedy.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import factorial, prod

import numpy as np
from scipy.stats import norm

NO_DIFFERENCE = "no difference measured"
_Z_95 = float(norm.ppf(0.975))
# Resamples are processed in blocks of this many, to keep the index arrays small in memory.
_BLOCK = 500


@dataclass(frozen=True)
class Interval:
    """A point estimate with its 95 percent interval."""

    estimate: float
    low: float
    high: float


@dataclass(frozen=True)
class Comparison:
    """Method a minus method b, in success rate."""

    estimate: float
    low: float
    high: float
    verdict: str  # "higher", "lower" or NO_DIFFERENCE, said of method a


def wilson_interval(successes: int, attempts: int, z: float = _Z_95) -> Interval:
    """Success rate with its Wilson score interval, for independent attempts.

    Unlike the textbook "rate plus or minus 1.96 standard errors", the Wilson interval stays
    inside [0, 1] and does not shrink to zero width when every attempt succeeds or every
    attempt fails. It treats all attempts as independent, so it ignores seed-to-seed variation;
    use `success_rate` for a method measured over several seeds.
    """
    if attempts <= 0:
        raise ValueError("attempts must be positive")
    if not 0 <= successes <= attempts:
        raise ValueError("successes must be between 0 and attempts")
    rate = successes / attempts
    z2 = z * z
    centre = (rate + z2 / (2 * attempts)) / (1 + z2 / attempts)
    half = (z / (1 + z2 / attempts)) * np.sqrt(
        rate * (1 - rate) / attempts + z2 / (4 * attempts**2)
    )
    return Interval(rate, max(0.0, centre - half), min(1.0, centre + half))


def success_rate(outcomes: np.ndarray, seed: int = 0, resamples: int = 10_000) -> Interval:
    """Success rate of one method, outcomes shape (seeds, attempts), with a bootstrap interval.

    Resamples seeds, then attempts within each resampled seed (see the module docstring), so
    the interval includes both seed-to-seed and attempt-to-attempt variation.
    """
    values = _as_outcomes(outcomes, ndim=2).astype(np.float64)
    boot = _bootstrap_means(values, seed, resamples)
    return _percentile_interval(values.mean(), boot)


def paired_difference(
    outcomes_a: np.ndarray,
    outcomes_b: np.ndarray,
    seed: int = 0,
    resamples: int = 10_000,
    *,
    shared_attempts: bool = False,
) -> Comparison:
    """Success rate of method a minus method b, each of shape (seeds, attempts).

    Paired bootstrap: each resample draws seeds with replacement, then attempts with replacement
    within each drawn seed, and applies the *same* drawn seeds and attempts to both methods.
    Because both methods face the same drawn starting conditions, conditions that are easy (or
    hard) for every method raise (or lower) both rates together and cancel in the difference.
    What remains is the part of the variation that actually separates the methods, so the
    interval is narrower than if the two methods were resampled independently.

    In code this is the same as bootstrapping the mean of the per-attempt difference
    a[s, i] - b[s, i], which is how it is computed.

    `shared_attempts` says that column i is the same starting condition in every seed. Each
    resample then draws one set of attempts and uses it for every drawn seed, so a condition
    that separates the methods in every seed is counted once, not once per seed. The interval
    is wider than without it whenever the seeds agree on which conditions separate the methods.
    """
    a = _as_outcomes(outcomes_a, ndim=2)
    b = _as_outcomes(outcomes_b, ndim=2)
    if a.shape != b.shape:
        raise ValueError(f"both methods need the same (seeds, attempts), got {a.shape}, {b.shape}")
    per_attempt = a.astype(np.float64) - b.astype(np.float64)
    boot = _bootstrap_means(per_attempt, seed, resamples, shared_attempts=shared_attempts)
    interval = _percentile_interval(per_attempt.mean(), boot)
    return Comparison(interval.estimate, interval.low, interval.high, _verdict(interval))


def seed_draws(n_seeds: int) -> list[tuple[tuple[int, ...], float]]:
    """Every set of `n_seeds` seeds drawn with replacement from `n_seeds`, with its probability.

    A set is the sorted indices of the drawn seeds: (0, 0, 3) stands for every order in which
    seed 0 comes up twice and seed 3 once. The probabilities sum to 1.
    """
    if n_seeds < 1:
        raise ValueError("n_seeds must be at least 1")
    orders = factorial(n_seeds)
    draws = []
    for chosen in combinations_with_replacement(range(n_seeds), n_seeds):
        same_orders = prod(factorial(count) for count in Counter(chosen).values())
        draws.append((chosen, orders / same_orders / n_seeds**n_seeds))
    return draws


def quartiles(values: Sequence[float]) -> dict | None:
    """Count, median and quartiles of a list of numbers, or None for an empty list."""
    if len(values) == 0:
        return None
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return {"count": len(values), "q1": float(q1), "median": float(median), "q3": float(q3)}


def _bootstrap_means(
    values: np.ndarray, seed: int, resamples: int, *, shared_attempts: bool = False
) -> np.ndarray:
    """Mean of `values` (seeds, attempts) under `resamples` two-level resamples.

    Each resample draws `seeds` seed indices with replacement, and `attempts` attempt indices
    with replacement: a fresh draw for each drawn seed, or with `shared_attempts` one draw used
    for every drawn seed. Returns the resampled means, shape (resamples,).
    """
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    n_seeds, n_attempts = values.shape
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, _BLOCK):
        count = min(_BLOCK, resamples - start)
        seed_idx = rng.integers(0, n_seeds, size=(count, n_seeds, 1))
        drawn_per_resample = 1 if shared_attempts else n_seeds
        attempt_idx = rng.integers(0, n_attempts, size=(count, drawn_per_resample, n_attempts))
        means[start : start + count] = values[seed_idx, attempt_idx].mean(axis=(1, 2))
    return means


def _percentile_interval(estimate: float, boot: np.ndarray) -> Interval:
    low, high = np.percentile(boot, [2.5, 97.5])
    return Interval(float(estimate), float(low), float(high))


def _verdict(interval: Interval) -> str:
    if interval.low > 0:
        return "higher"
    if interval.high < 0:
        return "lower"
    return NO_DIFFERENCE


def _as_outcomes(outcomes: np.ndarray, ndim: int) -> np.ndarray:
    outcomes = np.asarray(outcomes)
    if outcomes.dtype != np.bool_:
        raise TypeError(f"outcomes must be boolean, got {outcomes.dtype}")
    if outcomes.ndim != ndim or 0 in outcomes.shape:
        raise ValueError(f"outcomes must be a non-empty {ndim}-D array, got {outcomes.shape}")
    return outcomes
