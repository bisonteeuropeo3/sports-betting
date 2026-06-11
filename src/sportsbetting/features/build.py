"""Assemble the wide, leakage-safe per-match feature table that the ML model consumes.

Columns: Elo features (from :mod:`models.elo`) + home_/away_ form-rest-congestion features
and their diffs (from :mod:`features.form`). Weather and squad-strength features are joined
in here as those ingesters come online (P4 continued).
"""
from __future__ import annotations

import logging

import pandas as pd

from .. import config as _cfg
from ..config import PROCESSED_DIR, ensure_dirs
from ..ingest.results import load_matches
from ..models.elo import EloRatings
from . import form as form_mod

logger = logging.getLogger(__name__)

FEATURE_TABLE = PROCESSED_DIR / "features.parquet"
WEATHER_TABLE = PROCESSED_DIR / "weather.parquet"
SQUAD_TABLE = PROCESSED_DIR / "squad_strength.parquet"


def build_feature_table(matches: pd.DataFrame | None = None,
                        cfg: dict | None = None,
                        save: bool = False) -> pd.DataFrame:
    """Return the per-match feature table (one row per match_id)."""
    cfg = cfg or _cfg.load_config()
    window = cfg.get("features", {}).get("form_window", 10)
    if matches is None:
        matches = load_matches()

    # Elo (pre-match ratings + elo_diff).
    rated = EloRatings.from_config(cfg).compute(matches)

    # Team form / rest / congestion in long form, then split back to home/away.
    long = form_mod.add_rolling_features(form_mod.to_team_perspective(rated), window=window)
    fcols = form_mod.form_columns(window)
    home = long[long.is_home].set_index("match_id")[fcols].add_prefix("home_")
    away = long[~long.is_home].set_index("match_id")[fcols].add_prefix("away_")

    feats = (
        rated.set_index("match_id")[
            ["date", "year", "home_team", "away_team", "neutral", "tournament",
             "home_score", "away_score", "home_elo_pre", "away_elo_pre", "elo_diff", "result"]
        ]
        .join(home)
        .join(away)
    )
    # Differential features (home minus away) — usually the strongest signal for the model.
    for c in fcols:
        feats[f"{c}_diff"] = feats[f"home_{c}"] - feats[f"away_{c}"]

    # Optional weather join (only matches fetched so far; the rest stay NaN).
    if WEATHER_TABLE.exists():
        wx = pd.read_parquet(WEATHER_TABLE)
        feats = feats.reset_index().merge(wx, on="match_id", how="left").set_index("match_id")
        if "wx_temperature_2m_mean" in feats:
            # Heat-stress proxy: degrees above a 24C comfort threshold (0 when cooler).
            feats["wx_heat_stress"] = (feats["wx_temperature_2m_mean"] - 24.0).clip(lower=0)
        logger.info("joined weather for %d matches", int(wx["match_id"].nunique()))

    # Optional squad-strength join (FIFA editions; matches before 2019-09 stay NaN).
    if SQUAD_TABLE.exists():
        sq = pd.read_parquet(SQUAD_TABLE)
        feats = feats.reset_index().merge(sq, on="match_id", how="left").set_index("match_id")
        logger.info("joined squad strength for %d matches", int(sq["match_id"].nunique()))

    feats = feats.reset_index()
    if save:
        ensure_dirs()
        feats.to_parquet(FEATURE_TABLE, index=False)
        logger.info("wrote feature table %s (%d rows, %d cols)",
                    FEATURE_TABLE.name, len(feats), feats.shape[1])
    return feats


def load_feature_table(rebuild: bool = False, cfg: dict | None = None) -> pd.DataFrame:
    if rebuild or not FEATURE_TABLE.exists():
        return build_feature_table(cfg=cfg, save=True)
    return pd.read_parquet(FEATURE_TABLE)


def model_feature_columns(feats: pd.DataFrame) -> list[str]:
    """Numeric feature columns the gradient-boosting model consumes.

    The Elo gap (which already folds in home advantage) plus every home-minus-away
    differential (form, rest/congestion, squad strength). All are symmetric and meaningful
    at neutral venues, where 'home'/'away' is just listing order.
    """
    diffs = [c for c in feats.columns if c.endswith("_diff")]
    return ["elo_diff"] + [c for c in diffs if c != "elo_diff"]
