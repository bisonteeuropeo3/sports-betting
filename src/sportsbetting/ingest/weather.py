"""Match-day weather via the free, key-less Open-Meteo APIs.

Two stages, both cached to ``data/raw`` so re-runs are offline:
  1. Geocode each distinct (city, country) -> lat/lon  (Open-Meteo geocoding API).
  2. Pull the daily weather for that location + match date  (Open-Meteo archive API,
     coverage from 1940 onward).

Geocoding the full 49k-match history is a large batch (thousands of cities, rate-limited),
so the builder works on whatever match subset you hand it — e.g. just the 2022 World Cup —
and the feature table left-joins, leaving weather NaN where not yet fetched. Weather impact
at Qatar 2022 is small (climate-controlled stadiums); the signal matters more for qualifiers
and the 2026 World Cup.
"""
from __future__ import annotations

import json
import logging
import time

import pandas as pd
import requests

from ..config import RAW_DIR, ensure_dirs

logger = logging.getLogger(__name__)

_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_GEO_CACHE = RAW_DIR / "geocode_cache.json"
_WX_CACHE = RAW_DIR / "weather_cache.json"
_DAILY = ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
          "precipitation_sum", "wind_speed_10m_max", "relative_humidity_2m_mean"]


def _load_cache(path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_cache(path, cache: dict) -> None:
    ensure_dirs()
    path.write_text(json.dumps(cache), encoding="utf-8")


def geocode(city: str, country: str | None = None, *, cache: dict | None = None) -> tuple | None:
    """Return (lat, lon) for a city (cached). None if not found."""
    cache = _load_cache(_GEO_CACHE) if cache is None else cache
    key = f"{city}|{country or ''}"
    if key in cache:
        v = cache[key]
        return tuple(v) if v else None
    try:
        resp = requests.get(_GEOCODE_URL, params={"name": city, "count": 1, "language": "en"}, timeout=30)
        resp.raise_for_status()
        results = resp.json().get("results") or []
        coord = (results[0]["latitude"], results[0]["longitude"]) if results else None
    except Exception as exc:
        logger.warning("geocode failed for %s: %s", city, exc)
        coord = None
    cache[key] = list(coord) if coord else None
    _save_cache(_GEO_CACHE, cache)
    time.sleep(0.2)  # be polite to the free endpoint
    return coord


def fetch_daily_weather(lat: float, lon: float, date: str, *, cache: dict | None = None) -> dict | None:
    """Return the daily weather dict for a location + ISO date (cached)."""
    cache = _load_cache(_WX_CACHE) if cache is None else cache
    key = f"{lat:.3f},{lon:.3f}|{date}"
    if key in cache:
        return cache[key]
    try:
        resp = requests.get(_ARCHIVE_URL, params={
            "latitude": lat, "longitude": lon,
            "start_date": date, "end_date": date,
            "daily": ",".join(_DAILY), "timezone": "UTC",
        }, timeout=30)
        resp.raise_for_status()
        daily = resp.json().get("daily", {})
        out = {c: (daily.get(c) or [None])[0] for c in _DAILY}
    except Exception as exc:
        logger.warning("weather fetch failed (%s,%s,%s): %s", lat, lon, date, exc)
        out = None
    cache[key] = out
    _save_cache(_WX_CACHE, cache)
    time.sleep(0.2)
    return out


def build_match_weather(matches: pd.DataFrame) -> pd.DataFrame:
    """Geocode + fetch weather for the given matches; return [match_id, weather cols].

    Rows whose city cannot be geocoded or has no archive data are dropped (the caller
    left-joins, so they become NaN in the feature table).
    """
    geo_cache = _load_cache(_GEO_CACHE)
    wx_cache = _load_cache(_WX_CACHE)
    rows = []
    cities = matches[["city", "country"]].dropna().drop_duplicates()
    coords = {}
    for city, country in cities.itertuples(index=False):
        coords[(city, country)] = geocode(city, country, cache=geo_cache)
    logger.info("geocoded %d/%d distinct cities", sum(c is not None for c in coords.values()), len(coords))

    for r in matches.itertuples(index=False):
        coord = coords.get((r.city, r.country))
        if not coord:
            continue
        wx = fetch_daily_weather(coord[0], coord[1], r.date.strftime("%Y-%m-%d"), cache=wx_cache)
        if not wx:
            continue
        rows.append({"match_id": r.match_id, **{f"wx_{k}": v for k, v in wx.items()}})

    out = pd.DataFrame(rows)
    logger.info("weather rows: %d / %d matches", len(out), len(matches))
    return out
