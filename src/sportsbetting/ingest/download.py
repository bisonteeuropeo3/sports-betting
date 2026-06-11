"""Small, dependency-light HTTP download helper with on-disk caching.

Every external pull lands in ``data/raw`` first so re-runs are offline and reproducible.
Use ``force=True`` to refresh a cached file.
"""
from __future__ import annotations

import logging
from pathlib import Path

import requests

from ..config import RAW_DIR, ensure_dirs

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 60
_HEADERS = {"User-Agent": "sportsbetting-research/0.1 (+https://localhost)"}


def download(url: str, filename: str, *, force: bool = False, subdir: str | None = None) -> Path:
    """Download ``url`` to ``data/raw[/subdir]/filename``, caching unless ``force``.

    Returns the local path. Raises ``requests.HTTPError`` on a non-200 response.
    """
    ensure_dirs()
    dest_dir = RAW_DIR / subdir if subdir else RAW_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename

    if dest.exists() and not force:
        logger.info("cache hit: %s", dest.relative_to(RAW_DIR.parent))
        return dest

    logger.info("downloading %s -> %s", url, dest.relative_to(RAW_DIR.parent))
    resp = requests.get(url, headers=_HEADERS, timeout=DEFAULT_TIMEOUT)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    logger.info("saved %d bytes", len(resp.content))
    return dest
