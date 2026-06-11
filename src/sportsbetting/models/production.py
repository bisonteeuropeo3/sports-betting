"""Production ("live") forecasting model.

Trains on the **entire** match history (so it includes the 2022 World Cup and everything
through the latest ingest), and learns an isotonic **calibration** from a recent
out-of-sample window so the published probabilities are honest rather than overconfident.

Forecasts are a calibrated blend of two models that need only team identities (so any future
matchup can be predicted without assembling form/squad features):
  - Dixon-Coles goal model (gives expected goals + scoreline distribution)
  - Elo -> logistic 1X2

Calibration is fit like a mini walk-forward: train on everything before a cutoff, predict the
recent window out-of-sample, fit isotonic on those predictions vs. actual results. The final
model is then refit on ALL data for the freshest ratings and wrapped with that calibrator.

Persists to ``data/processed/production_model.joblib`` so day-to-day forecasting just loads it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from .. import config as _cfg
from ..backtest import metrics
from ..config import PROCESSED_DIR, ensure_dirs
from .calibration import IsotonicCalibrator
from .elo import EloProbModel, EloRatings
from .poisson import DixonColesModel

logger = logging.getLogger(__name__)

MODEL_PATH = PROCESSED_DIR / "production_model.joblib"


@dataclass
class ProductionModel:
    blend_dc: float = 0.6           # weight on Dixon-Coles in the blend (Elo gets 1 - this)
    calib_months: int = 24          # recent window used to learn calibration
    half_life_days: float = 730.0
    initial_elo: float = 1500.0
    home_advantage: float = 65.0

    elo_ratings: dict = field(default_factory=dict)
    elo_prob: EloProbModel | None = None
    dc: DixonColesModel | None = None
    calibrator: IsotonicCalibrator | None = None
    trained_through: pd.Timestamp | None = None
    calib_report: dict = field(default_factory=dict)

    # --- internals ---------------------------------------------------------
    def _elo_features(self, fixtures: pd.DataFrame) -> pd.DataFrame:
        rh = fixtures["home_team"].map(lambda t: self.elo_ratings.get(t, self.initial_elo))
        ra = fixtures["away_team"].map(lambda t: self.elo_ratings.get(t, self.initial_elo))
        neutral = fixtures["neutral"].astype(bool)
        elo_diff = rh.to_numpy() - ra.to_numpy()
        elo_diff = elo_diff + np.where(neutral, 0.0, self.home_advantage)
        return pd.DataFrame({"elo_diff": elo_diff, "neutral": neutral.to_numpy()})

    def _raw_blend(self, fixtures: pd.DataFrame) -> np.ndarray:
        p_dc = self.dc.predict_proba(fixtures)
        p_elo = self.elo_prob.predict_proba(self._elo_features(fixtures))
        return self.blend_dc * p_dc + (1.0 - self.blend_dc) * p_elo

    # --- fitting -----------------------------------------------------------
    def fit(self, matches: pd.DataFrame, cfg: dict | None = None) -> "ProductionModel":
        cfg = cfg or _cfg.load_config()
        e = cfg.get("elo", {})
        self.initial_elo = e.get("initial_rating", 1500.0)
        self.home_advantage = e.get("home_advantage", 65.0)
        self.half_life_days = cfg.get("goal_model", {}).get("time_decay_half_life_days", 730.0)

        matches = matches.dropna(subset=["home_score", "away_score"]).sort_values("date")
        latest = matches["date"].max()
        cutoff = latest - pd.DateOffset(months=self.calib_months)

        # 1) Learn calibration out-of-sample on the recent window.
        early = matches[matches["date"] < cutoff]
        calib = matches[matches["date"] >= cutoff]
        dc_e = DixonColesModel(half_life_days=self.half_life_days).fit(early, ref_date=cutoff)
        rater_e = EloRatings.from_config(cfg)
        rated_e = rater_e.compute(early)
        elo_e = EloProbModel().fit(rated_e)

        p_dc = dc_e.predict_proba(calib)
        elo_feat = self._calib_elo_features(calib, rater_e.ratings, cfg)
        p_elo = elo_e.predict_proba(elo_feat)
        blend = self.blend_dc * p_dc + (1.0 - self.blend_dc) * p_elo
        y = calib["result"].tolist()

        self.calibrator = IsotonicCalibrator().fit(blend, y)
        self.elo_prob = elo_e  # placeholder; replaced below after full refit
        self.calib_report = {
            "n_calib": len(calib),
            "window_from": str(cutoff.date()),
            "uncalibrated": {k: round(v, 4) for k, v in metrics.evaluate(blend, y).items()},
            "calibrated": {k: round(v, 4)
                           for k, v in metrics.evaluate(self.calibrator.transform(blend), y).items()},
        }

        # 2) Refit on ALL data for the freshest ratings/strengths.
        self.dc = DixonColesModel(half_life_days=self.half_life_days).fit(matches, ref_date=latest + pd.Timedelta(days=1))
        rater = EloRatings.from_config(cfg)
        rated = rater.compute(matches)
        self.elo_ratings = dict(rater.ratings)
        self.elo_prob = EloProbModel().fit(rated)
        self.trained_through = latest
        logger.info("production model trained through %s (%d matches); calib window from %s",
                    latest.date(), len(matches), cutoff.date())
        return self

    def _calib_elo_features(self, fixtures, ratings, cfg) -> pd.DataFrame:
        ha = cfg.get("elo", {}).get("home_advantage", 65.0)
        init = cfg.get("elo", {}).get("initial_rating", 1500.0)
        rh = fixtures["home_team"].map(lambda t: ratings.get(t, init)).to_numpy()
        ra = fixtures["away_team"].map(lambda t: ratings.get(t, init)).to_numpy()
        neutral = fixtures["neutral"].astype(bool).to_numpy()
        elo_diff = rh - ra + np.where(neutral, 0.0, ha)
        return pd.DataFrame({"elo_diff": elo_diff, "neutral": neutral})

    # --- prediction --------------------------------------------------------
    def predict_proba(self, fixtures: pd.DataFrame) -> np.ndarray:
        """Calibrated [H, D, A] probabilities for a fixtures frame."""
        return self.calibrator.transform(self._raw_blend(fixtures))

    def predict_match(self, home: str, away: str, neutral: bool = True) -> dict:
        fixtures = pd.DataFrame([{"home_team": home, "away_team": away, "neutral": neutral}])
        probs = self.predict_proba(fixtures)[0]
        lam, mu = self.dc._rates(home, away, neutral)
        mat = self.dc.score_matrix(home, away, neutral)
        i, j = np.unravel_index(mat.argmax(), mat.shape)
        unseen = [t for t in (home, away) if t not in self.elo_ratings]
        return {
            "home": home, "away": away, "neutral": neutral,
            "p_home": float(probs[0]), "p_draw": float(probs[1]), "p_away": float(probs[2]),
            "exp_goals_home": round(float(lam), 2), "exp_goals_away": round(float(mu), 2),
            "likely_score": f"{i}-{j}",
            "elo_home": round(self.elo_ratings.get(home, self.initial_elo)),
            "elo_away": round(self.elo_ratings.get(away, self.initial_elo)),
            "unseen_teams": unseen,
        }

    # --- persistence -------------------------------------------------------
    def save(self, path=MODEL_PATH) -> None:
        ensure_dirs()
        joblib.dump(self, path)
        logger.info("saved production model -> %s", path)

    @staticmethod
    def load(path=MODEL_PATH) -> "ProductionModel":
        return joblib.load(path)
