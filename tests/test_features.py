"""Leakage and correctness tests for the form/rest features."""
import numpy as np
import pandas as pd

from sportsbetting.features import form as form_mod


def _toy_matches(n=300, seed=1):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(6)]
    dates = pd.date_range("2015-01-01", periods=n, freq="5D")
    rows = []
    for k, d in enumerate(dates):
        h, a = rng.choice(teams, size=2, replace=False)
        hg, ag = int(rng.poisson(1.4)), int(rng.poisson(1.1))
        rows.append({"match_id": k, "date": d, "home_team": h, "away_team": a,
                     "home_score": hg, "away_score": ag, "neutral": False,
                     "tournament": "Friendly"})
    return pd.DataFrame(rows)


def test_form_features_no_leakage_prefix_stability():
    """Form for the first K matches must be identical whether computed on the prefix or
    the full timeline — i.e. no future match leaks into earlier features."""
    df = _toy_matches(300)
    window = 10
    full = form_mod.add_rolling_features(form_mod.to_team_perspective(df), window)
    prefix = form_mod.add_rolling_features(
        form_mod.to_team_perspective(df[df.match_id < 120]), window)

    cols = form_mod.form_columns(window)
    full_first = full[full.match_id < 120].sort_values(["team", "match_id"])[["match_id", "team"] + cols]
    pref = prefix.sort_values(["team", "match_id"])[["match_id", "team"] + cols]
    merged = full_first.merge(pref, on=["match_id", "team"], suffixes=("_full", "_pre"))
    for c in cols:
        np.testing.assert_allclose(
            merged[f"{c}_full"].fillna(-1).to_numpy(),
            merged[f"{c}_pre"].fillna(-1).to_numpy(),
            rtol=1e-9, err_msg=f"leakage detected in {c}",
        )


def test_first_match_has_no_prior_form():
    df = _toy_matches(50)
    long = form_mod.add_rolling_features(form_mod.to_team_perspective(df), 10)
    # Each team's earliest match has no prior data: days_rest and prior-mean form are NaN.
    firsts = long.sort_values("date").groupby("team").head(1)
    assert firsts["days_rest"].isna().all()
    assert firsts["form_ppg_l10"].isna().all()
    assert (firsts["matches_30d"] == 0).all()
