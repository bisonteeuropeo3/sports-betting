"""National-team squad strength from FIFA-game per-player ratings.

We aggregate the FIFA player database (one CSV per edition) into per-country strength:
overall depth (top-23 / top-11 mean), the single best player, and per-line strength
(attack / midfield / defence / goalkeeper), plus mean age.

Crucially we keep **multiple editions** (FIFA 20-23) and map every match to the edition
current at kickoff, so a 2020 match uses FIFA 20 ratings and a Nov-2022 World Cup match uses
FIFA 23 (released Sept 2022, before the tournament) — leakage-safe, not a single stale
snapshot. Matches before the earliest edition (pre-2019-09) get no squad features (NaN); the
gradient-boosting model handles missing values natively.

Schemas differ between uploaders (lowercase `nationality_name` vs CamelCase `Nationality`),
so column lookup is tolerant of name variants.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..config import RAW_DIR

logger = logging.getLogger(__name__)

EDITIONS = [20, 21, 22, 23]  # players_NN.csv present in data/raw

# FIFA nationality spelling -> martj42 team name (only the ones that differ).
FIFA_TO_MARTJ42 = {
    "Korea Republic": "South Korea", "Korea DPR": "North Korea",
    "IR Iran": "Iran", "USA": "United States", "China PR": "China",
    "Czech Republic": "Czechia",
}

_COL_CANDIDATES = {
    "overall": ["overall", "Overall"],
    "nationality": ["nationality_name", "nationality", "Nationality"],
    "positions": ["player_positions", "Positions", "BestPosition"],
    "age": ["age", "Age"],
}

_POS_LINE = {}
for _p in ["GK"]:
    _POS_LINE[_p] = "GK"
for _p in ["CB", "RCB", "LCB", "LB", "RB", "LWB", "RWB", "SW"]:
    _POS_LINE[_p] = "DEF"
for _p in ["CDM", "RDM", "LDM", "DM", "CM", "RCM", "LCM", "CAM", "LAM", "RAM", "LM", "RM", "AM"]:
    _POS_LINE[_p] = "MID"
for _p in ["ST", "RS", "LS", "CF", "RF", "LF", "LW", "RW", "FW"]:
    _POS_LINE[_p] = "ATT"

SQUAD_COLS = ["sq_overall", "sq_top11", "sq_best", "sq_att", "sq_mid", "sq_def", "sq_gk", "sq_age"]


def _pick(df: pd.DataFrame, key: str) -> str:
    for c in _COL_CANDIDATES[key]:
        if c in df.columns:
            return c
    raise KeyError(f"no column for {key} among {_COL_CANDIDATES[key]}")


def _load_edition(nn: int) -> pd.DataFrame:
    path = RAW_DIR / f"players_{nn}.csv"
    raw = pd.read_csv(path, low_memory=False)
    out = pd.DataFrame({
        "overall": pd.to_numeric(raw[_pick(raw, "overall")], errors="coerce"),
        "age": pd.to_numeric(raw[_pick(raw, "age")], errors="coerce"),
        "nat": raw[_pick(raw, "nationality")].astype(str),
        "pos": raw[_pick(raw, "positions")].astype(str),
    }).dropna(subset=["overall"])
    out["team"] = out["nat"].replace(FIFA_TO_MARTJ42)
    first_pos = out["pos"].str.strip().str.split(r"[,\s]+").str[0]
    out["line"] = first_pos.map(_POS_LINE)
    return out


def _squad_table(players: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for team, g in players.groupby("team", sort=False):
        def line_mean(line: str, k: int) -> float:
            s = g.loc[g.line == line, "overall"].nlargest(k)
            return float(s.mean()) if len(s) else np.nan
        top23 = g.nlargest(23, "overall")
        rows.append({
            "team": team,
            "sq_overall": top23["overall"].mean(),
            "sq_top11": g.nlargest(11, "overall")["overall"].mean(),
            "sq_best": g["overall"].max(),
            "sq_att": line_mean("ATT", 5),
            "sq_mid": line_mean("MID", 5),
            "sq_def": line_mean("DEF", 5),
            "sq_gk": line_mean("GK", 2),
            "sq_age": top23["age"].mean(),
        })
    return pd.DataFrame(rows).set_index("team")


def build_edition_strengths() -> dict[int, pd.DataFrame]:
    tables = {}
    for nn in EDITIONS:
        if (RAW_DIR / f"players_{nn}.csv").exists():
            tables[nn] = _squad_table(_load_edition(nn))
            logger.info("FIFA %d squad strengths for %d nations", nn, len(tables[nn]))
    return tables


def edition_for_date(d: pd.Timestamp) -> int | None:
    """FIFA edition current at a match date (editions release in September)."""
    nn = (d.year + 1 if d.month >= 9 else d.year) - 2000
    if nn < min(EDITIONS):
        return None
    return min(nn, max(EDITIONS))


def build_match_squad(matches: pd.DataFrame) -> pd.DataFrame:
    """Return [match_id, home/away squad features + diffs] for matches with an edition."""
    strengths = build_edition_strengths()
    if not strengths:
        logger.warning("no FIFA player files found in data/raw")
        return pd.DataFrame(columns=["match_id"])

    rows = []
    for r in matches.itertuples(index=False):
        nn = edition_for_date(r.date)
        if nn is None or nn not in strengths:
            continue
        tbl = strengths[nn]
        h = tbl.loc[r.home_team] if r.home_team in tbl.index else None
        a = tbl.loc[r.away_team] if r.away_team in tbl.index else None
        row = {"match_id": r.match_id}
        for c in SQUAD_COLS:
            row[f"home_{c}"] = float(h[c]) if h is not None else np.nan
            row[f"away_{c}"] = float(a[c]) if a is not None else np.nan
        rows.append(row)

    out = pd.DataFrame(rows)
    for c in SQUAD_COLS:
        out[f"{c}_diff"] = out[f"home_{c}"] - out[f"away_{c}"]
    logger.info("squad features for %d / %d matches", len(out), len(matches))
    return out
