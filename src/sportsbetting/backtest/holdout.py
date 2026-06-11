"""The headline experiment: train on everything before the 2022 World Cup, then predict
every 2022 World Cup match (the held-out test set).

Models, all through one metrics harness:
  - ``elo``         : Elo gap -> multinomial logistic 1X2
  - ``dixon_coles`` : time-decayed Poisson goal model
  - ``gbm``         : XGBoost over the full feature table, isotonic-calibrated
  - ``ensemble``    : mean of Elo + Dixon-Coles + GBM, isotonic-calibrated

Calibration uses a temporal slice of the training data (never the test set), and the GBM
uses an inner temporal validation split for early stopping — both leakage-safe.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .. import config as _cfg
from ..features.build import build_feature_table, model_feature_columns
from ..models.calibration import IsotonicCalibrator
from ..models.elo import EloProbModel
from ..models.gbm import GBMModel
from ..models.poisson import DixonColesModel
from . import metrics

logger = logging.getLogger(__name__)

WC_TOURNAMENT = "FIFA World Cup"
MODEL_CHOICES = ["elo", "dixon_coles", "gbm", "ensemble"]


def _prepare(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Build the feature table and split into pre-tournament train / WC2022 test."""
    feats = build_feature_table(cfg=cfg, save=False)
    start = pd.Timestamp(cfg["holdout"]["wc2022_start"])
    end = pd.Timestamp(cfg["holdout"]["wc2022_end"])
    min_year = cfg["data"]["min_year"]
    train = feats[(feats["date"] < start) & (feats["year"] >= min_year)].copy()
    test = feats[(feats["tournament"] == WC_TOURNAMENT)
                 & (feats["date"] >= start) & (feats["date"] <= end)].copy()
    if test.empty:
        raise RuntimeError("No 2022 World Cup matches found; run `ingest` first.")
    return train, test, start


def select_wc2022(matches: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    start = pd.Timestamp(cfg["holdout"]["wc2022_start"])
    end = pd.Timestamp(cfg["holdout"]["wc2022_end"])
    return matches[(matches["tournament"] == WC_TOURNAMENT)
                   & (matches["date"] >= start) & (matches["date"] <= end)].copy()


def _temporal_split(df: pd.DataFrame, frac: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically; the last ``frac`` becomes the held-out tail."""
    df = df.sort_values("date")
    cut = int(len(df) * (1 - frac))
    return df.iloc[:cut], df.iloc[cut:]


def _predict(model: str, train: pd.DataFrame, test: pd.DataFrame,
             cfg: dict, ref_date: pd.Timestamp) -> np.ndarray:
    if model == "elo":
        return EloProbModel().fit(train).predict_proba(test)
    if model == "dixon_coles":
        return DixonColesModel.from_config(cfg).fit(train, ref_date=ref_date).predict_proba(test)

    features = model_feature_columns(train)
    if model == "gbm":
        fit_part, calib = _temporal_split(train)
        inner_fit, inner_val = _temporal_split(fit_part)
        gbm = GBMModel(features).fit(inner_fit, val=inner_val)
        cal = IsotonicCalibrator().fit(gbm.predict_proba(calib), calib["result"].tolist())
        return cal.transform(gbm.predict_proba(test))
    if model == "ensemble":
        fit_part, calib = _temporal_split(train)
        inner_fit, inner_val = _temporal_split(fit_part)
        gbm = GBMModel(features).fit(inner_fit, val=inner_val)
        dc = DixonColesModel.from_config(cfg).fit(fit_part, ref_date=ref_date)
        elo = EloProbModel().fit(fit_part)

        def blend(df: pd.DataFrame) -> np.ndarray:
            return (gbm.predict_proba(df) + dc.predict_proba(df) + elo.predict_proba(df)) / 3.0

        cal = IsotonicCalibrator().fit(blend(calib), calib["result"].tolist())
        return cal.transform(blend(test))
    raise ValueError(f"unknown model: {model}")


def run_wc2022_backtest(cfg: dict | None = None, model: str = "ensemble") -> tuple[pd.DataFrame, dict]:
    cfg = cfg or _cfg.load_config()
    train, test, start = _prepare(cfg)
    logger.info("train matches: %d | test (WC2022) matches: %d", len(train), len(test))

    probs = _predict(model, train, test, cfg, start)
    pred = test[["date", "home_team", "away_team", "home_score", "away_score", "result"]].copy()
    pred[["p_home", "p_draw", "p_away"]] = probs
    pred["pred"] = pd.Series(probs.argmax(axis=1), index=pred.index).map({0: "H", 1: "D", 2: "A"})
    pred["correct"] = pred["pred"] == pred["result"]
    return pred, metrics.evaluate(probs, test["result"].tolist())


def run_all_models(cfg: dict | None = None) -> dict[str, dict]:
    cfg = cfg or _cfg.load_config()
    train, test, start = _prepare(cfg)
    out: dict[str, dict] = {"naive": _bookmaker_naive_baseline(test)}
    for m in MODEL_CHOICES:
        probs = _predict(m, train, test, cfg, start)
        out[m] = metrics.evaluate(probs, test["result"].tolist())
    return out


def _bookmaker_naive_baseline(test: pd.DataFrame) -> dict:
    base = test["result"].value_counts(normalize=True)
    row = [base.get("H", 0.0), base.get("D", 0.0), base.get("A", 0.0)]
    probs = np.tile(row, (len(test), 1))
    return metrics.evaluate(probs, test["result"].tolist())
