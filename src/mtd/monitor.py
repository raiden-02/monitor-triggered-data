"""The run-time monitor: scores how unfamiliar each control step looks.

Random network distillation (Burda et al., 2018). A *target* network is built with random
weights and never trained. A *predictor* network is trained to reproduce the target's output on
the training features. On features like the training ones the predictor has learned the
target's answer, so the error is small. On unfamiliar features it has had no practice, so the
error is large. The score of a step is that squared error.

The input is the policy's feature vector for one control step (pictures and hand), shape (D,).
Features are standardised per dimension with the mean and spread of the fit data, then clipped,
so one unusually large dimension cannot dominate the score.

The firing rule watches one attempt's scores: it ignores the opening steps, then fires once the
score has been above the threshold for a few steps in a row. Whether the rule fires in an attempt
at a threshold depends only on the attempt's *sustained peak* (`sustained_peak`): the highest
score that stays reached for that many steps in a row after the opening. The rule fires exactly
when the threshold lies below it, which turns both ways of setting a threshold into a choice
among the sustained peaks of the calibration attempts:

- `novelty_threshold`: fires in at most a given share of successful training-look attempts.
- `failure_threshold`: firing best matches failing, over attempts whose outcome is known.

Typical use:

    monitor = fit(train_features, seed=0)
    peaks = [sustained_peak(monitor.score(f), consecutive=3, opening_steps=16) for f in attempts]
    monitor = monitor.with_threshold(novelty_threshold(peaks, false_alarm_rate=0.05))
    rule = FiringRule(monitor.threshold, consecutive=3, opening_steps=16)
    for features in attempt:
        if rule.update(monitor.score(features[None])[0]):
            ...  # the expert takes over
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Standardised features are clipped to this many spreads from the mean, as in Burda et al.
_CLIP = 5.0
# Smallest per-dimension spread, so constant dimensions do not divide by zero.
_MIN_STD = 1e-6
_FORMAT_VERSION = 1


def _target_net(input_dim: int, hidden: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden), nn.LeakyReLU(), nn.Linear(hidden, output_dim)
    )


def _predictor_net(input_dim: int, hidden: int, output_dim: int) -> nn.Sequential:
    # One layer deeper than the target, so it can match the target on familiar inputs.
    return nn.Sequential(
        nn.Linear(input_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, output_dim),
    )


@dataclass(frozen=True, eq=False)
class RNDMonitor:
    """A fitted monitor. `threshold` is None until `with_threshold` is called."""

    target: nn.Sequential
    predictor: nn.Sequential
    mean: np.ndarray  # (D,) float32
    std: np.ndarray  # (D,) float32
    hidden: int
    output_dim: int
    threshold: float | None = None
    version: str = field(init=False)

    def __post_init__(self) -> None:
        self.target.eval()
        self.predictor.eval()
        object.__setattr__(self, "version", self._compute_version())

    @property
    def input_dim(self) -> int:
        return int(self.mean.shape[0])

    def score(self, features: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        """Squared error between predictor and target for each row of `features` (N, D).

        Returns float64 scores of shape (N,). The error is averaged over the output units, so
        the scale does not depend on `output_dim`.
        """
        features = _as_matrix(features, self.input_dim)
        device = next(self.predictor.parameters()).device
        scores = np.empty(len(features), dtype=np.float64)
        with torch.no_grad():
            for start in range(0, len(features), batch_size):
                x = _normalise(features[start : start + batch_size], self.mean, self.std, device)
                error = (self.predictor(x) - self.target(x)).pow(2).mean(dim=1)
                scores[start : start + len(x)] = error.cpu().numpy()
        return scores

    def with_threshold(self, threshold: float) -> RNDMonitor:
        """The same networks with a threshold set; the version id changes with it."""
        return replace(self, threshold=float(threshold))

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "format_version": _FORMAT_VERSION,
                "hidden": self.hidden,
                "output_dim": self.output_dim,
                "threshold": self.threshold,
                "mean": torch.from_numpy(self.mean),
                "std": torch.from_numpy(self.std),
                "target": self.target.state_dict(),
                "predictor": self.predictor.state_dict(),
                "version": self.version,
            },
            Path(path),
        )

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> RNDMonitor:
        """Load a saved monitor and check that its weights still hash to the saved version."""
        saved = torch.load(Path(path), map_location=device, weights_only=True)
        if saved["format_version"] != _FORMAT_VERSION:
            raise ValueError(f"unsupported monitor file format {saved['format_version']}")
        mean = saved["mean"].cpu().numpy()
        target = _target_net(len(mean), saved["hidden"], saved["output_dim"]).to(device)
        predictor = _predictor_net(len(mean), saved["hidden"], saved["output_dim"]).to(device)
        target.load_state_dict(saved["target"])
        predictor.load_state_dict(saved["predictor"])
        monitor = cls(
            target=target,
            predictor=predictor,
            mean=mean,
            std=saved["std"].cpu().numpy(),
            hidden=saved["hidden"],
            output_dim=saved["output_dim"],
            threshold=saved["threshold"],
        )
        if monitor.version != saved["version"]:
            raise ValueError(f"monitor file {path} does not match its stored version id")
        return monitor

    def _compute_version(self) -> str:
        """First 16 hex digits of a SHA-256 over weights, normalisation and threshold."""
        digest = hashlib.sha256()
        for net in (self.target, self.predictor):
            for name, tensor in net.state_dict().items():
                digest.update(name.encode())
                digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        digest.update(self.mean.astype(np.float32).tobytes())
        digest.update(self.std.astype(np.float32).tobytes())
        digest.update(repr(self.threshold).encode())
        return digest.hexdigest()[:16]


def fit(
    features: np.ndarray,
    seed: int,
    *,
    hidden: int = 256,
    output_dim: int = 64,
    epochs: int = 20,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    device: str | torch.device = "cpu",
) -> RNDMonitor:
    """Fit a monitor on familiar features (N, D) and return it without a threshold.

    The seed fixes the random target, the predictor's starting weights and the order of the
    training batches, so the same seed and features give the same monitor on the CPU. (On a
    GPU, some matrix kernels add in a varying order and results may differ in the last digits.)
    """
    features = _as_matrix(features, None)
    if len(features) < 2:
        raise ValueError("fit needs at least two feature vectors")
    mean = features.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(features.std(axis=0, dtype=np.float64), _MIN_STD).astype(np.float32)

    input_dim = features.shape[1]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        target = _target_net(input_dim, hidden, output_dim).to(device)
        predictor = _predictor_net(input_dim, hidden, output_dim).to(device)
    target.requires_grad_(False)

    x_all = _normalise(features, mean, std, device)
    with torch.no_grad():
        y_all = target(x_all)

    optimiser = torch.optim.Adam(predictor.parameters(), lr=learning_rate)
    order_rng = torch.Generator().manual_seed(seed)
    predictor.train()
    for _ in range(epochs):
        order = torch.randperm(len(x_all), generator=order_rng).to(device)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            loss = (predictor(x_all[batch]) - y_all[batch]).pow(2).mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
    return RNDMonitor(target, predictor, mean, std, hidden, output_dim)


@dataclass
class FiringRule:
    """Fires once the score has been above `threshold` for `consecutive` steps in a row.

    Requiring several steps in a row ignores single-step spikes (a blurred frame, a motion
    glitch). The first `opening_steps` scores of an attempt are not consulted: while the policy
    makes its first plans, every attempt scores high, in the training look as well. Call `reset`
    at the start of every attempt and `update` once per step from step 0. Once fired, `update`
    keeps returning True for as long as the scores stay above the threshold.
    """

    threshold: float
    consecutive: int = 3
    opening_steps: int = 0
    _run: int = field(default=0, init=False, repr=False)
    _step: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.consecutive < 1:
            raise ValueError("consecutive must be at least 1")
        if self.opening_steps < 0:
            raise ValueError("opening_steps must not be negative")

    def reset(self) -> None:
        """Start a new attempt."""
        self._run = 0
        self._step = 0

    def update(self, score: float) -> bool:
        """Take the next step's score; True when the rule fires at this step."""
        consulted = self._step >= self.opening_steps
        self._step += 1
        self._run = self._run + 1 if consulted and score > self.threshold else 0
        return self._run >= self.consecutive


def sustained_peak(scores: np.ndarray, consecutive: int, opening_steps: int) -> float:
    """The highest score held for `consecutive` steps in a row after the opening steps.

    A `FiringRule` with the same settings fires in this attempt exactly when its threshold is
    below this value. Returns -inf when the attempt is too short for the rule to ever fire.
    """
    scores = np.asarray(scores, dtype=np.float64)[opening_steps:]
    if scores.size < consecutive:
        return -math.inf
    windows = np.lib.stride_tricks.sliding_window_view(scores, consecutive)
    return float(windows.min(axis=1).max())


def first_fire_step(
    scores: np.ndarray, threshold: float, consecutive: int, opening_steps: int = 0
) -> int:
    """The step at which a `FiringRule` watching these scores first fires, or -1 if never."""
    rule = FiringRule(threshold, consecutive, opening_steps)
    for step, score in enumerate(scores):
        if rule.update(float(score)):
            return step
    return -1


def novelty_threshold(peaks: np.ndarray, false_alarm_rate: float) -> float:
    """The lowest threshold that at most `false_alarm_rate` of `peaks` lie above.

    Fed the `sustained_peak` values of successful training-look attempts, the rule at this
    threshold fires in at most that share of them. The attempts must be ones the monitor was not
    fitted on: on its own fit data the predictor has an unfairly small error, which would put the
    threshold too low and fire too often elsewhere.
    """
    peaks = np.asarray(peaks, dtype=np.float64).ravel()
    if peaks.size == 0:
        raise ValueError("novelty_threshold needs at least one peak")
    if not 0.0 < false_alarm_rate < 1.0:
        raise ValueError("false_alarm_rate must be between 0 and 1")
    # The smallest observed peak with at most the given share strictly above it.
    allowed_above = math.floor(false_alarm_rate * peaks.size)
    return float(np.sort(peaks)[peaks.size - 1 - allowed_above])


@dataclass(frozen=True)
class FailureThreshold:
    """The failure threshold and how well "the rule fired" matches "the attempt failed" at it."""

    threshold: float
    balanced_accuracy: float  # mean of sensitivity and specificity
    sensitivity: float  # share of failed attempts in which the rule fired
    specificity: float  # share of successful attempts in which it did not


def failure_threshold(peaks: np.ndarray, failed: np.ndarray) -> FailureThreshold:
    """The threshold at which firing best matches failing: highest balanced accuracy.

    `peaks` are the attempts' `sustained_peak` values and `failed` whether each attempt failed.
    The candidates are the observed peaks (between two neighbouring peaks every threshold fires
    in the same attempts). Ties go to the higher threshold, which fires less often.
    Balanced accuracy weighs failed and successful attempts equally, so a rule that always or
    never fires scores 0.5 however rare failures are.
    """
    peaks = np.asarray(peaks, dtype=np.float64).ravel()
    failed = np.asarray(failed, dtype=bool).ravel()
    if peaks.shape != failed.shape:
        raise ValueError("one failure label per attempt")
    if failed.all() or not failed.any():
        raise ValueError("failure_threshold needs both failed and successful attempts")
    candidates = np.unique(peaks[np.isfinite(peaks)])
    if candidates.size == 0:
        raise ValueError("no attempt is long enough for the rule to fire")
    fires = peaks[None, :] > candidates[:, None]  # (candidates, attempts)
    sensitivity = fires[:, failed].mean(axis=1)
    specificity = 1.0 - fires[:, ~failed].mean(axis=1)
    balanced = (sensitivity + specificity) / 2
    # The last candidate with the best value: candidates are sorted ascending.
    best = int(np.flatnonzero(balanced == balanced.max())[-1])
    return FailureThreshold(
        threshold=float(candidates[best]),
        balanced_accuracy=float(balanced[best]),
        sensitivity=float(sensitivity[best]),
        specificity=float(specificity[best]),
    )


def _normalise(
    features: np.ndarray, mean: np.ndarray, std: np.ndarray, device: str | torch.device
) -> torch.Tensor:
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    mean_t = torch.as_tensor(mean, device=device)
    std_t = torch.as_tensor(std, device=device)
    return ((x - mean_t) / std_t).clamp(-_CLIP, _CLIP)


def _as_matrix(features: np.ndarray, expected_dim: int | None) -> np.ndarray:
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(f"features must have shape (N, D), got {features.shape}")
    if expected_dim is not None and features.shape[1] != expected_dim:
        raise ValueError(f"monitor expects D={expected_dim}, got D={features.shape[1]}")
    return features
