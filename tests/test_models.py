"""Model tests, including the critical no-leakage property for Elo ratings."""
import numpy as np
import pandas as pd

from sportsbetting.models.elo import EloRatings
from sportsbetting.models.poisson import DixonColesModel


def _toy_matches(n=200, seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(8)]
    dates = pd.date_range("2010-01-01", periods=n, freq="7D")
    rows = []
    for d in dates:
        h, a = rng.choice(teams, size=2, replace=False)
        hg, ag = rng.poisson(1.4), rng.poisson(1.1)
        rows.append({"date": d, "home_team": h, "away_team": a,
                     "home_score": hg, "away_score": ag, "neutral": False,
                     "tournament": "Friendly", "goal_diff": hg - ag})
    df = pd.DataFrame(rows)
    df["year"] = df["date"].dt.year
    df["result"] = np.where(df["goal_diff"] > 0, "H", np.where(df["goal_diff"] < 0, "A", "D"))
    return df


def test_elo_no_leakage_prefix_stability():
    """A match's pre-match rating must depend only on earlier matches.

    Therefore Elo computed on a *prefix* of the timeline must yield identical pre-match
    ratings for those rows as Elo computed on the full timeline. If future matches leaked
    into earlier ratings, this would fail.
    """
    df = _toy_matches(300)
    full = EloRatings().compute(df)
    prefix = EloRatings().compute(df.iloc[:120])

    cols = ["home_elo_pre", "away_elo_pre"]
    np.testing.assert_allclose(
        full.iloc[:120][cols].to_numpy(),
        prefix[cols].to_numpy(),
        rtol=1e-9,
    )


def test_elo_compute_is_idempotent():
    df = _toy_matches(150)
    elo = EloRatings()
    first = elo.compute(df)["home_elo_pre"].to_numpy()
    second = elo.compute(df)["home_elo_pre"].to_numpy()
    np.testing.assert_allclose(first, second, rtol=1e-12)


def test_dixon_coles_probs_are_valid():
    df = _toy_matches(400)
    dc = DixonColesModel(half_life_days=3650).fit(df)
    probs = dc.predict_proba(df.iloc[:20])
    assert probs.shape == (20, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)
    assert (probs >= 0).all()


def test_dixon_coles_score_matrix_normalised():
    df = _toy_matches(400)
    dc = DixonColesModel().fit(df)
    mat = dc.score_matrix("T0", "T1", neutral=True)
    assert abs(mat.sum() - 1.0) < 1e-9
