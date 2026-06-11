"""Probabilistic forecast metrics for 1X2 (Home / Draw / Away) predictions.

Probabilities are always passed as an ``(n, 3)`` array with columns ordered
``[H, D, A]`` (see :data:`CLASSES`). Outcomes are an iterable of 'H'/'D'/'A'.

The primary metric for ordered football outcomes is the **Ranked Probability Score**
(RPS, Epstein 1969; popularised for football by Constantinou & Fenton 2012): it rewards
probability mass placed *near* the true ordered outcome, so predicting a draw when the
home side wins is penalised less than predicting an away win. Lower is better for RPS,
log-loss and Brier; higher is better for accuracy.
"""
from __future__ import annotations

import numpy as np

CLASSES = ["H", "D", "A"]  # ordinal order: Home win < Draw < Away win
_INDEX = {c: i for i, c in enumerate(CLASSES)}


def _onehot(outcomes) -> np.ndarray:
    y = np.zeros((len(outcomes), len(CLASSES)), dtype=float)
    for row, o in zip(y, outcomes):
        row[_INDEX[str(o)]] = 1.0
    return y


def ranked_probability_score(probs, outcomes) -> float:
    """Mean RPS over the matches. ``probs`` shape (n, 3) ordered [H, D, A]."""
    p = np.asarray(probs, dtype=float)
    y = _onehot(outcomes)
    cum_p = np.cumsum(p, axis=1)
    cum_y = np.cumsum(y, axis=1)
    # Sum the squared cumulative differences over the first r-1 categories.
    rps = ((cum_p[:, :-1] - cum_y[:, :-1]) ** 2).sum(axis=1) / (p.shape[1] - 1)
    return float(rps.mean())


def log_loss(probs, outcomes, eps: float = 1e-15) -> float:
    """Mean multiclass log-loss (cross-entropy)."""
    p = np.clip(np.asarray(probs, dtype=float), eps, 1.0)
    y = _onehot(outcomes)
    return float(-(y * np.log(p)).sum(axis=1).mean())


def brier_score(probs, outcomes) -> float:
    """Mean multiclass Brier score (sum of squared errors across the 3 classes)."""
    p = np.asarray(probs, dtype=float)
    y = _onehot(outcomes)
    return float(((p - y) ** 2).sum(axis=1).mean())


def accuracy(probs, outcomes) -> float:
    """Top-1 accuracy: fraction where argmax(prob) matches the outcome."""
    p = np.asarray(probs, dtype=float)
    pred_idx = p.argmax(axis=1)
    true_idx = np.array([_INDEX[str(o)] for o in outcomes])
    return float((pred_idx == true_idx).mean())


def evaluate(probs, outcomes) -> dict[str, float]:
    """Return all metrics in one dict (n, rps, log_loss, brier, accuracy)."""
    return {
        "n": int(len(outcomes)),
        "rps": ranked_probability_score(probs, outcomes),
        "log_loss": log_loss(probs, outcomes),
        "brier": brier_score(probs, outcomes),
        "accuracy": accuracy(probs, outcomes),
    }
