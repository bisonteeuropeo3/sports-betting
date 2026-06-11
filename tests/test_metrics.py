"""Sanity tests for the forecast metrics (columns ordered [H, D, A])."""
import numpy as np

from sportsbetting.backtest import metrics


def test_rps_perfect_is_zero():
    probs = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    assert metrics.ranked_probability_score(probs, ["H", "A"]) == 0.0


def test_rps_worst_case_is_one():
    # Predict Home with certainty, outcome is Away (the far end) -> RPS 1.0.
    assert metrics.ranked_probability_score([[1.0, 0.0, 0.0]], ["A"]) == 1.0


def test_rps_rewards_adjacent_over_distant():
    # Truth = Home. Predicting Draw should beat predicting Away (ordinal closeness).
    near = metrics.ranked_probability_score([[0.0, 1.0, 0.0]], ["H"])
    far = metrics.ranked_probability_score([[0.0, 0.0, 1.0]], ["H"])
    assert near < far


def test_accuracy_argmax():
    probs = [[0.6, 0.3, 0.1], [0.1, 0.2, 0.7]]
    assert metrics.accuracy(probs, ["H", "A"]) == 1.0
    assert metrics.accuracy(probs, ["D", "A"]) == 0.5


def test_log_loss_and_brier_nonnegative():
    rng = np.random.default_rng(0)
    p = rng.dirichlet([1, 1, 1], size=50)
    y = rng.choice(["H", "D", "A"], size=50)
    assert metrics.log_loss(p, y) >= 0
    assert metrics.brier_score(p, y) >= 0
