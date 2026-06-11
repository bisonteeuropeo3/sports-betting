"""Team form, rest and congestion features (derived purely from match results).

We reshape the match table to one row per (match, team) — each team's own perspective —
then compute rolling aggregates over that team's **earlier** matches only:

  - ``days_rest``       : days since the team's previous match (fatigue / freshness)
  - ``matches_30d``     : matches played in the prior 30 days (fixture congestion)
  - ``matches_60d``     : matches played in the prior 60 days
  - ``form_ppg_l{N}``   : average points/game over the last N matches
  - ``gf_avg_l{N}``     : average goals scored over the last N matches
  - ``ga_avg_l{N}``     : average goals conceded over the last N matches

These are the "player condition / fitness" proxies (rest + congestion) plus recent form,
all leakage-safe by construction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_BASE = ["match_id", "date", "neutral", "tournament"]


def to_team_perspective(matches: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (match, team) with gf/ga/points from that team's view."""
    h = matches[_BASE + ["home_team", "away_team", "home_score", "away_score"]].rename(
        columns={"home_team": "team", "away_team": "opponent",
                 "home_score": "gf", "away_score": "ga"})
    h["is_home"] = True
    a = matches[_BASE + ["away_team", "home_team", "away_score", "home_score"]].rename(
        columns={"away_team": "team", "home_team": "opponent",
                 "away_score": "gf", "home_score": "ga"})
    a["is_home"] = False
    long = pd.concat([h, a], ignore_index=True)
    long["points"] = np.where(long.gf > long.ga, 3, np.where(long.gf == long.ga, 1, 0))
    return long.sort_values(["team", "date", "match_id"]).reset_index(drop=True)


def _count_prior_within(dates: pd.Series, days: int) -> np.ndarray:
    """For each match (dates ascending) count the team's earlier matches within `days`.

    Two-pointer over the sorted dates; the current match is excluded. Leakage-safe.
    """
    d = dates.to_numpy(dtype="datetime64[D]")
    horizon = np.timedelta64(days, "D")
    out = np.empty(len(d), dtype=np.int64)
    start = 0
    for i in range(len(d)):
        while d[i] - d[start] > horizon:
            start += 1
        out[i] = i - start  # earlier matches still inside the window
    return out


def add_rolling_features(long: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Add the leakage-safe rolling form/rest/congestion columns to the long table."""
    df = long.copy()
    grp = df.groupby("team", sort=False)

    # Rest: gap to the previous match (NaN for a team's first-ever match).
    df["days_rest"] = grp["date"].diff().dt.days

    # Congestion: matches in the prior 30 / 60 days (current match excluded).
    for days in (30, 60):
        df[f"matches_{days}d"] = grp["date"].transform(
            lambda s, _d=days: _count_prior_within(s, _d)
        )

    # Form over the last `window` matches, using only matches before the current one.
    def _prior_mean(col: str) -> pd.Series:
        return (
            df.groupby("team")[col]
            .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
        )

    df[f"form_ppg_l{window}"] = _prior_mean("points")
    df[f"gf_avg_l{window}"] = _prior_mean("gf")
    df[f"ga_avg_l{window}"] = _prior_mean("ga")
    return df


FORM_COLS_TEMPLATE = ["days_rest", "matches_30d", "matches_60d",
                      "form_ppg_l{w}", "gf_avg_l{w}", "ga_avg_l{w}"]


def form_columns(window: int = 10) -> list[str]:
    return [c.format(w=window) for c in FORM_COLS_TEMPLATE]
