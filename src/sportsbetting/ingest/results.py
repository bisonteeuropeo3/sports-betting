"""Ingest the martj42 international results dataset into a clean match table.

Source columns: date, home_team, away_team, home_score, away_score, tournament,
city, country, neutral. We add typed/derived fields and persist to parquet.
"""
from __future__ import annotations

import logging

import pandas as pd

from ..config import (
    PROCESSED_DIR,
    RESULTS_CSV_URL,
    SHOOTOUTS_CSV_URL,
    ensure_dirs,
)
from .download import download

logger = logging.getLogger(__name__)

PROCESSED_MATCHES = PROCESSED_DIR / "matches.parquet"


def _load_raw_results(force: bool = False) -> pd.DataFrame:
    path = download(RESULTS_CSV_URL, "results.csv", force=force)
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def _load_raw_shootouts(force: bool = False) -> pd.DataFrame:
    path = download(SHOOTOUTS_CSV_URL, "shootouts.csv", force=force)
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def build_matches(force: bool = False) -> pd.DataFrame:
    """Download, clean, and persist the unified match table; return it.

    Derived columns:
      - ``year``: calendar year of the match
      - ``total_goals``: home_score + away_score
      - ``result``: 'H' / 'D' / 'A' from the home team's perspective (90-min score)
      - ``goal_diff``: home_score - away_score
      - ``neutral``: bool (already in source, coerced)
      - ``shootout_winner``: team that won a penalty shootout, if any (knockout ties)
    """
    ensure_dirs()
    df = _load_raw_results(force=force).copy()

    # Drop rows without a recorded score (future/abandoned fixtures).
    df = df.dropna(subset=["home_score", "away_score"]).reset_index(drop=True)
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = df["neutral"].astype(bool)

    df["year"] = df["date"].dt.year
    df["goal_diff"] = df["home_score"] - df["away_score"]
    df["total_goals"] = df["home_score"] + df["away_score"]
    df["result"] = pd.cut(
        df["goal_diff"], bins=[-100, -1, 0, 100], labels=["A", "D", "H"]
    ).astype("string")

    # Attach shootout winners (for knockout ties decided on penalties).
    try:
        shoot = _load_raw_shootouts(force=force)[["date", "home_team", "away_team", "winner"]]
        shoot = shoot.rename(columns={"winner": "shootout_winner"})
        df = df.merge(shoot, on=["date", "home_team", "away_team"], how="left")
    except Exception as exc:  # shootouts are non-essential; never block the pipeline
        logger.warning("could not merge shootouts: %s", exc)
        df["shootout_winner"] = pd.NA

    df = df.sort_values("date").reset_index(drop=True)
    df["match_id"] = df.index.astype("int64")

    df.to_parquet(PROCESSED_MATCHES, index=False)
    logger.info(
        "wrote %d matches (%s .. %s) -> %s",
        len(df),
        df["date"].min().date(),
        df["date"].max().date(),
        PROCESSED_MATCHES.relative_to(PROCESSED_DIR.parent.parent),
    )
    return df


def load_matches(rebuild: bool = False, force: bool = False) -> pd.DataFrame:
    """Return the processed match table, building it if absent or ``rebuild``."""
    if rebuild or force or not PROCESSED_MATCHES.exists():
        return build_matches(force=force)
    return pd.read_parquet(PROCESSED_MATCHES)
