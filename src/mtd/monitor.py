"""The run-time monitor: scores how unfamiliar each control step looks.

Random network distillation (Burda et al., 2018). A *target* network is built with random
weights and never trained. A *predictor* network is trained to reproduce the target's output on
the training features. On features like the training ones the predictor has learned the
target's answer, so the error is small. On unfamiliar features it has had no practice, so the
error is large. The score of a step is that squared error.

The input is the policy's feature vector for one control step (pictures and hand), shape (D,).
Features are standardised per dimension with the mean and spread of the fit data, then clipped,
so one unusually large dimension cannot dominate the score.

Typical use:

    monitor = fit(train_features, seed=0)
    threshold = calibrate(monitor.score(held_out_familiar_features), false_alarm_rate=0.05)
    monitor = monitor.with_threshold(threshold)
    rule = FiringRule(monitor.threshold)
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


@dataclass(frozen=True)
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


def calibrate(scores: np.ndarray, false_alarm_rate: float = 0.05) -> float:
    """The threshold that at most `false_alarm_rate` of these familiar scores exceed.

    `scores` must come from familiar steps the monitor was *not* fitted on (held-out successful
    attempts in the training look): on its own training data the predictor has an unfairly
    small error, which would put the threshold too low and fire too often.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if scores.size == 0:
        raise ValueError("calibrate needs at least one score")
    if not 0.0 < false_alarm_rate < 1.0:
        raise ValueError("false_alarm_rate must be between 0 and 1")
    # The smallest observed score with at most the given share strictly above it.
    allowed_above = math.floor(false_alarm_rate * scores.size)
    return float(np.sort(scores)[scores.size - 1 - allowed_above])


@dataclass
class FiringRule:
    """Fires once the score has been above `threshold` for `consecutive` steps in a row.

    Requiring several steps in a row ignores single-step spikes (a blurred frame, a motion
    glitch). Call `reset` at the start of every attempt. Once fired, `update` keeps returning
    True for as long as the scores stay above the threshold.
    """

    threshold: float
    consecutive: int = 3
    _run: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.consecutive < 1:
            raise ValueError("consecutive must be at least 1")

    def reset(self) -> None:
        self._run = 0

    def update(self, score: float) -> bool:
        self._run = self._run + 1 if score > self.threshold else 0
        return self._run >= self.consecutive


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
