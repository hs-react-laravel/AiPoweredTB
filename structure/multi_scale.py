"""Micro, intermediate, and major ATR structure.

The initial thresholds are experimental:

- micro, 1 ATR, entry timing
- intermediate, 2.5 ATR, trade management
- major, 5 ATR, major trend detection

Each scale is an independent directional-change pass. A coarser threshold
keeps the larger reversals. ATR is Wilder ATR(14) when the caller does not
pass a series, the same length RollE uses for its stop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from features.indicators import atr as wilder_atr
from structure.directional_change import DirectionalChange
from structure.errors import StructureError, require_int
from structure.progress import ProgressLog
from structure.swing_detector import REQUIRED_COLUMNS
from structure.swing_geometry import Swing


@dataclass(frozen=True)
class Scale:
    """One named ATR reversal."""

    name: str
    atr_multiple: float
    purpose: str


@dataclass(frozen=True)
class ScaleResult:
    """Swings confirmed at one scale."""

    name: str
    atr_multiple: float
    purpose: str
    swings: tuple[Swing, ...]


SCALES = (
    Scale("micro", 1.0, "entry timing"),
    Scale("intermediate", 2.5, "trade management"),
    Scale("major", 5.0, "major trend detection"),
)
ATR_LENGTH = 14


def detect_scales(
    candles: pd.DataFrame,
    atr: np.ndarray | None = None,
    *,
    atr_length: int = ATR_LENGTH,
    scales: tuple[Scale, ...] = SCALES,
    progress: ProgressLog | None = None,
) -> tuple[ScaleResult, ...]:
    """Run directional change at each scale on the same candles."""

    if not scales:
        raise StructureError("scales must include at least one reversal")
    if progress is not None:
        progress.log(f"Wilder ATR({atr_length}) on {len(candles):,} candles")
    ranges = _ranges(candles, atr, atr_length)
    results = []
    for scale in scales:
        if progress is not None:
            progress.log(f"{scale.name}: directional change at {scale.atr_multiple:g} ATR")
        swings = DirectionalChange(scale.atr_multiple, scale.name).detect(
            candles,
            ranges,
            on_progress=None if progress is None else progress.bar_callback(f"{scale.name} DC"),
        )
        if progress is not None:
            progress.log(f"{scale.name}: {len(swings):,} confirmed swings")
        results.append(ScaleResult(scale.name, scale.atr_multiple, scale.purpose, swings))
    return tuple(results)


def _ranges(candles: pd.DataFrame, atr: np.ndarray | None, atr_length: int) -> np.ndarray:
    if atr is not None:
        return np.asarray(atr, dtype=np.float64)
    length = require_int("atr_length", atr_length, minimum=1)
    if not isinstance(candles, pd.DataFrame):
        raise StructureError("candles must be a dataframe")
    missing = [name for name in REQUIRED_COLUMNS if name not in candles.columns]
    if missing:
        raise StructureError(f"candles are missing {', '.join(missing)}")
    return wilder_atr(
        candles["high"].to_numpy(dtype=np.float64),
        candles["low"].to_numpy(dtype=np.float64),
        candles["close"].to_numpy(dtype=np.float64),
        length,
    )
