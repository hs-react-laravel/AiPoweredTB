"""Point-in-time detection of swing prediction events from structure columns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.swing_events.config import (
    EVENT_E1,
    EVENT_E2,
    EVENT_E3,
    EVENT_E4,
    EVENT_E5,
    EVENT_E6,
    EVENT_NAMES,
    EVENT_PRIORITY,
    STRUCTURE_INPUT_COLUMNS,
    EventConfig,
    DEFAULT_CONFIG,
)

_EVENT_COLUMN = {event_id: f"event_{event_id.lower()}" for event_id in EVENT_NAMES}


def event_column(event_id: str) -> str:
    if event_id not in EVENT_NAMES:
        raise ValueError(f"unknown event id {event_id}")
    return _EVENT_COLUMN[event_id]


def _require_columns(frame: pd.DataFrame) -> None:
    missing = [name for name in STRUCTURE_INPUT_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"frame is missing structure columns: {missing}")


def detect_events(
    frame: pd.DataFrame,
    config: EventConfig | None = None,
) -> pd.DataFrame:
    """Add boolean ``event_e*`` columns aligned to ``frame`` row order.

    E6 (periodic refresh) is not detected here; the sampler applies it from
    ``max_refresh_bars`` relative to the last selected prediction bar.
    """

    config = config or DEFAULT_CONFIG
    _require_columns(frame)
    count = len(frame)
    out = frame.copy()

    bars_since = out["bars_since_swing"].to_numpy(dtype=np.float64)
    has_swing = out["has_swing"].to_numpy(dtype=np.float64)
    bos = out["structure_bos"].to_numpy(dtype=np.float64)
    choch = out["structure_choch"].to_numpy(dtype=np.float64)
    side = out["structure_side"].to_numpy(dtype=np.float64)
    retracement = out["structure_retracement"].to_numpy(dtype=np.float64)

    e1 = (has_swing >= 0.5) & (bars_since == 0.0)
    e2 = np.isfinite(bos) & (bos != 0.0)
    e3 = np.isfinite(choch) & (choch != 0.0)
    prev_side = np.roll(side, 1)
    prev_side[0] = side[0]
    e4 = np.isfinite(side) & np.isfinite(prev_side) & (side != prev_side)
    prev_retr = np.roll(retracement, 1)
    prev_retr[0] = 0.0
    threshold = float(config.retracement_threshold)
    crossed = (
        np.isfinite(retracement)
        & (retracement >= threshold)
        & (
            (prev_retr < threshold)
            | (~np.isfinite(prev_retr))
        )
    )
    e5 = crossed & (has_swing >= 0.5)

    flags = {
        EVENT_E1: e1,
        EVENT_E2: e2,
        EVENT_E3: e3,
        EVENT_E4: e4,
        EVENT_E5: e5,
    }
    for event_id, mask in flags.items():
        column = event_column(event_id)
        active = mask if config.is_enabled(event_id) else np.zeros(count, dtype=bool)
        out[column] = active

    return out


def fired_event_ids(row: pd.Series, config: EventConfig | None = None) -> tuple[str, ...]:
    """Event ids that fired on a single bar, in priority order."""

    config = config or DEFAULT_CONFIG
    fired: list[str] = []
    for event_id in EVENT_NAMES:
        if event_id == EVENT_E6:
            continue
        if not config.is_enabled(event_id):
            continue
        if bool(row.get(event_column(event_id), False)):
            fired.append(event_id)
    fired.sort(key=lambda event_id: EVENT_PRIORITY[event_id])
    return tuple(fired)


def primary_event_id(event_ids: tuple[str, ...]) -> str | None:
    if not event_ids:
        return None
    return min(event_ids, key=lambda event_id: EVENT_PRIORITY[event_id])