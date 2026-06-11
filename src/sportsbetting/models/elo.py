"""World-Football-style Elo ratings + a calibrated rating->1X2 probability model.

Two pieces:

``EloRatings`` walks the full match history in date order and records each team's
rating **before** every match (leakage-safe by construction), updating afterwards with a
margin-of-victory multiplier and a match-importance-scaled K factor. It exposes
``compute(matches)`` which returns the match table with ``home_elo_pre``,
``away_elo_pre`` and ``elo_diff`` columns added.

``EloProbModel`` fits a multinomial logistic regression mapping ``elo_diff`` -> P(H/D/A)
on *training* matches only, turning the rating gap into calibrated 1X2 probabilities.
Elo alone gives a two-outcome expectation; the logistic layer learns the draw rate and
the rating->probability slope from data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .. import config as _cfg
from ..backtest.metrics import CLASSES

# --- match-importance K multipliers ----------------------------------------
# Applied on top of the base K. World Football Elo uses higher weights for more
# important matches; these are pragmatic buckets keyed off the tournament string.
_IMPORTANCE: list[tuple[tuple[str, ...], float]] = [
    (("fifa world cup",), 1.5),                # finals (incl. qualifiers handled below)
    (("olympic",), 0.75),
    (("uefa euro", "copa am", "african cup", "afc asian", "gold cup",
      "confederations", "uefa nations"), 1.25),
    (("friendly",), 0.5),
]


def importance_multiplier(tournament: str) -> float:
    """Return the K-factor multiplier for a tournament name (case-insensitive)."""
    t = str(tournament).lower()
    if "qualif" in t:                       # any qualifier (WC/continental)
        return 1.0
    for needles, mult in _IMPORTANCE:
        if any(n in t for n in needles):
            return mult
    return 1.0                              # default: minor/continental misc.


def _mov_multiplier(goal_diff: int) -> float:
    """Margin-of-victory multiplier (World Football Elo)."""
    g = abs(int(goal_diff))
    if g <= 1:
        return 1.0
    if g == 2:
        return 1.5
    return (11.0 + g) / 8.0


class EloRatings:
    def __init__(
        self,
        initial: float = 1500.0,
        k_factor: float = 40.0,
        home_advantage: float = 65.0,
        mov: bool = True,
    ) -> None:
        self.initial = initial
        self.k_factor = k_factor
        self.home_advantage = home_advantage
        self.mov = mov
        self.ratings: dict[str, float] = {}

    @classmethod
    def from_config(cls, cfg: dict | None = None) -> "EloRatings":
        cfg = cfg or _cfg.load_config()
        e = cfg.get("elo", {})
        return cls(
            initial=e.get("initial_rating", 1500.0),
            k_factor=e.get("k_factor", 40.0),
            home_advantage=e.get("home_advantage", 65.0),
            mov=e.get("mov_enabled", True),
        )

    def _rating(self, team: str) -> float:
        return self.ratings.get(team, self.initial)

    def compute(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Return ``matches`` (date-sorted) with pre-match Elo + ``elo_diff`` added.

        ``elo_diff`` = home_elo_pre - away_elo_pre + home_advantage (0 at neutral venues),
        i.e. the effective rating gap the probability model consumes.
        """
        self.ratings = {}  # reset so compute() is idempotent across calls
        df = matches.sort_values("date").reset_index(drop=True)
        home_pre = np.empty(len(df))
        away_pre = np.empty(len(df))

        for i, row in enumerate(df.itertuples(index=False)):
            h, a = row.home_team, row.away_team
            rh, ra = self._rating(h), self._rating(a)
            home_pre[i] = rh
            away_pre[i] = ra

            adv = 0.0 if bool(row.neutral) else self.home_advantage
            exp_home = 1.0 / (1.0 + 10.0 ** (-(rh + adv - ra) / 400.0))
            score_home = 1.0 if row.goal_diff > 0 else (0.5 if row.goal_diff == 0 else 0.0)

            k = self.k_factor * importance_multiplier(row.tournament)
            if self.mov:
                k *= _mov_multiplier(row.goal_diff)
            delta = k * (score_home - exp_home)
            self.ratings[h] = rh + delta
            self.ratings[a] = ra - delta

        df["home_elo_pre"] = home_pre
        df["away_elo_pre"] = away_pre
        df["elo_diff"] = home_pre - away_pre
        df.loc[~df["neutral"].astype(bool), "elo_diff"] += self.home_advantage
        return df


class EloProbModel:
    """Multinomial logistic regression: elo_diff (+ neutral flag) -> P(H/D/A)."""

    def __init__(self) -> None:
        self.clf = LogisticRegression(max_iter=1000, C=1.0)
        self._order: list[int] | None = None  # column permutation to [H, D, A]

    @staticmethod
    def _features(df: pd.DataFrame) -> np.ndarray:
        return np.column_stack([
            df["elo_diff"].to_numpy(dtype=float) / 100.0,   # scale for conditioning
            df["neutral"].astype(int).to_numpy(),
        ])

    def fit(self, train: pd.DataFrame) -> "EloProbModel":
        x = self._features(train)
        y = train["result"].astype(str).to_numpy()
        self.clf.fit(x, y)
        # Map the classifier's class order onto our canonical [H, D, A].
        classes = list(self.clf.classes_)
        self._order = [classes.index(c) for c in CLASSES]
        return self

    def predict_proba(self, matches: pd.DataFrame) -> np.ndarray:
        if self._order is None:
            raise RuntimeError("EloProbModel.fit must be called before predict_proba")
        proba = self.clf.predict_proba(self._features(matches))
        return proba[:, self._order]
