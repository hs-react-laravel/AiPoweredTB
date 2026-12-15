"""Disk cache for multi-scale swing paths next to the candle parquet.

The cache is valid only when the candle fingerprint and the structure recipe
match. A new bar, a changed close, or a different ATR scale invalidates it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from structure.errors import StructureError
from structure.multi_scale import ATR_LENGTH, SCALES

CACHE_VERSION = "1.0.0"
SCALE_NAMES = tuple(scale.name for scale in SCALES)


def cache_path(root: Path, exchange: str, market: str, symbol: str, timeframe: str) -> Path:
    return root / exchange / market / symbol / f"{timeframe}.structure.json"


def fingerprint(candles: pd.DataFrame) -> dict:
    """Identity of the stored series that produced the swings."""

    if candles.empty:
        raise StructureError("candles must not be empty")
    opens = candles["open_time_ms"].to_numpy(dtype="int64")
    closes = candles["close"].to_numpy(dtype="float64")
    return {
        "rows": int(len(candles)),
        "first_open_time_ms": int(opens[0]),
        "last_open_time_ms": int(opens[-1]),
        "last_available_at_ms": int(candles["available_at_ms"].iloc[-1]),
        "last_close": round(float(closes[-1]), 8),
        "atr_length": ATR_LENGTH,
        "scales": [[scale.name, float(scale.atr_multiple)] for scale in SCALES],
        "cache_version": CACHE_VERSION,
    }


def load(path: Path, candles: pd.DataFrame) -> dict[str, list[dict]] | None:
    """Return cached swings when the file matches the current candles."""

    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("cache_version") != CACHE_VERSION:
        return None
    if payload.get("fingerprint") != fingerprint(candles):
        return None
    swings = payload.get("swings")
    if not isinstance(swings, dict):
        return None
    if tuple(swings) != SCALE_NAMES:
        return None
    for name in SCALE_NAMES:
        rows = swings.get(name)
        if not isinstance(rows, list):
            return None
        for row in rows:
            if not _valid_row(row):
                return None
    return {name: list(swings[name]) for name in SCALE_NAMES}


def save(path: Path, candles: pd.DataFrame, swings: dict[str, list[dict]]) -> None:
    """Write swings after a full multi-scale pass."""

    if tuple(swings) != SCALE_NAMES:
        raise StructureError("swing cache must include micro, intermediate, and major")
    for name in SCALE_NAMES:
        for row in swings[name]:
            if not _valid_row(row):
                raise StructureError(f"invalid swing row in {name}")
    payload = {
        "cache_version": CACHE_VERSION,
        "fingerprint": fingerprint(candles),
        "swings": swings,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _valid_row(row: object) -> bool:
    if not isinstance(row, dict):
        return False
    required = ("pivot", "confirm", "price", "direction", "relation")
    if any(key not in row for key in required):
        return False
    if row["direction"] not in ("up", "down"):
        return False
    pivot = row["pivot"]
    confirm = row["confirm"]
    if isinstance(pivot, bool) or isinstance(confirm, bool):
        return False
    if not isinstance(pivot, int) or not isinstance(confirm, int):
        return False
    try:
        float(row["price"])
    except (TypeError, ValueError):
        return False
    return isinstance(row["relation"], str)