"""Central configuration: filesystem paths, key dates, data-source URLs, and YAML config.

Paths are derived from the repository root so the project is location-independent. The
experiment knobs (Elo K, decay half-life, betting thresholds, ...) live in
``configs/default.yaml`` and are loaded via :func:`load_config`.
"""
from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# --- Filesystem layout ------------------------------------------------------
# This file is src/sportsbetting/config.py -> repo root is two parents up from src.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
CONFIGS_DIR = PROJECT_ROOT / "configs"

DEFAULT_CONFIG_PATH = CONFIGS_DIR / "default.yaml"

# --- Key dates --------------------------------------------------------------
WC2022_START = date(2022, 11, 20)  # Qatar opening match (Qatar 0-2 Ecuador)
WC2022_END = date(2022, 12, 18)    # Final (Argentina 3-3 France, 4-2 pens)

# --- Data-source URLs -------------------------------------------------------
# martj42/international_results: the canonical open dataset of every men's international
# from 1872 to the present, refreshed continuously.
_MARTJ42 = "https://raw.githubusercontent.com/martj42/international_results/master"
RESULTS_CSV_URL = f"{_MARTJ42}/results.csv"
GOALSCORERS_CSV_URL = f"{_MARTJ42}/goalscorers.csv"
SHOOTOUTS_CSV_URL = f"{_MARTJ42}/shootouts.csv"
FORMER_NAMES_CSV_URL = f"{_MARTJ42}/former_names.csv"


def ensure_dirs() -> None:
    """Create the data/report directories if they do not yet exist."""
    for d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=8)
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML experiment config (defaults to ``configs/default.yaml``).

    Date-like strings under ``holdout`` are parsed to :class:`datetime.date` for
    convenience. The result is cached per path.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    holdout = cfg.get("holdout", {})
    for key in ("wc2022_start", "wc2022_end"):
        if isinstance(holdout.get(key), str):
            holdout[key] = datetime.strptime(holdout[key], "%Y-%m-%d").date()
    return cfg
