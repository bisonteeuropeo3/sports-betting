"""Multiclass isotonic calibration for 1X2 probabilities.

Fits one isotonic regression per class (predicted prob -> empirical frequency) on a held-out
calibration set, then renormalises so the three calibrated probabilities sum to 1. This is
the standard fix for the favourite-overconfidence we observed in the raw goal model: it pulls
extreme probabilities back toward their realised hit rate without touching the ranking.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ..backtest.metrics import CLASSES, _onehot


class IsotonicCalibrator:
    def __init__(self) -> None:
        self.iso: list[IsotonicRegression] = []

    def fit(self, probs, outcomes) -> "IsotonicCalibrator":
        p = np.asarray(probs, dtype=float)
        y = _onehot(list(outcomes))
        self.iso = []
        for c in range(len(CLASSES)):
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            ir.fit(p[:, c], y[:, c])
            self.iso.append(ir)
        return self

    def transform(self, probs) -> np.ndarray:
        p = np.asarray(probs, dtype=float)
        out = np.column_stack([self.iso[c].transform(p[:, c]) for c in range(len(CLASSES))])
        out = np.clip(out, 1e-6, None)
        return out / out.sum(axis=1, keepdims=True)
