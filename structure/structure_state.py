"""Real-time market structure reader.

Each closed bar is scored from swings whose confirmation time is at or
before that bar's close, and from break levels that were confirmed on an
earlier bar. A swing cannot break itself. Replaying a prefix of the candles
reproduces the same states as the full read up to that close.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from structure.bos import break_of_structure
from structure.choch import change_of_character
from structure.classifier import pattern_name, regime, step_reversal, swing_relation
from structure.errors import StructureError
from structure.support_resistance import Zone, break_zones, fresh_zone, nearest_zones
from structure.swing_detector import _candles
from structure.progress import BarProgress
from structure.swing_geometry import Swing
from structure.swing_ownership import swing_ownership
from structure.structure_strength import impulse_and_retracement, persistence, quality, strength

STATE_COLUMNS = (
    "index",
    "confirmed_at_ms",
    "structure",
    "pattern",
    "reversal",
    "relation",
    "bos",
    "choch",
    "ownership",
    "support",
    "resistance",
    "persistence",
    "strength",
    "quality",
    "retracement",
    "impulse",
)


@dataclass(frozen=True)
class BarState:
    """Structure book at one candle close."""

    index: int
    confirmed_at_ms: int
    structure: str
    pattern: str
    reversal: str
    relation: str
    bos: str
    choch: str
    ownership: str
    support: float | None
    resistance: float | None
    persistence: int
    strength: float
    quality: str
    retracement: float | None
    impulse: float | None


def read_structure(
    candles: pd.DataFrame,
    swings: tuple[Swing, ...] | list[Swing],
    *,
    on_progress: BarProgress | None = None,
) -> tuple[BarState, ...]:
    """Read one state per closed candle."""

    frame = _candles(candles)
    grouped = _swings_by_bar(swings, frame)
    phase = ""
    relations: list[str] = []
    latest_high = ""
    latest_low = ""
    previous_high: float | None = None
    previous_low: float | None = None
    protected_high: float | None = None
    protected_low: float | None = None
    high_broken = False
    low_broken = False
    zones: tuple[Zone, ...] = ()
    confirmed: list[Swing] = []
    states: list[BarState] = []
    closes = frame["close"].to_numpy(dtype="float64")
    available = frame["available_at_ms"].to_numpy(dtype="int64")

    total = len(frame)
    for index in range(total):
        if on_progress is not None:
            on_progress(index, total)
        prior = regime(latest_high, latest_low)
        close = float(closes[index])
        bos = break_of_structure(
            prior,
            close,
            high=protected_high,
            low=protected_low,
            high_broken=high_broken,
            low_broken=low_broken,
        )
        choch = change_of_character(
            prior,
            close,
            high=protected_high,
            low=protected_low,
            high_broken=high_broken,
            low_broken=low_broken,
        )
        if bos == "up" or choch == "up":
            high_broken = True
        if bos == "down" or choch == "down":
            low_broken = True
        zones = break_zones(zones, close)
        reversal = ""
        relation = ""
        for swing in grouped.get(index, ()):
            if swing.direction == "up":
                relation = swing_relation("up", swing.pivot_price, previous_high)
                previous_high = swing.pivot_price
                if relation:
                    latest_high = relation
                protected_high = swing.pivot_price
                high_broken = False
                zones = zones + (fresh_zone("resistance", swing.pivot_price, swing.pivot_index, swing.confirmed_at_ms),)
            else:
                relation = swing_relation("down", swing.pivot_price, previous_low)
                previous_low = swing.pivot_price
                if relation:
                    latest_low = relation
                protected_low = swing.pivot_price
                low_broken = False
                zones = zones + (fresh_zone("support", swing.pivot_price, swing.pivot_index, swing.confirmed_at_ms),)
            if relation:
                relations.append(relation)
                phase, event = step_reversal(phase, relation)
                if event:
                    reversal = event
            confirmed.append(swing)
        current = regime(latest_high, latest_low)
        run = persistence(relations, current)
        impulse, retracement = impulse_and_retracement(confirmed, current)
        support, resistance = nearest_zones(zones, close)
        states.append(
            BarState(
                index=index,
                confirmed_at_ms=int(available[index]),
                structure=current,
                pattern=pattern_name(current, reversal),
                reversal=reversal,
                relation=relation,
                bos=bos,
                choch=choch,
                ownership=swing_ownership(current, high_broken=high_broken, low_broken=low_broken),
                support=support,
                resistance=resistance,
                persistence=run,
                strength=strength(run, current),
                quality=quality(latest_high, latest_low),
                retracement=retracement,
                impulse=impulse,
            )
        )
    return tuple(states)


def state_frame(states: tuple[BarState, ...] | list[BarState]) -> pd.DataFrame:
    """One row per candle close."""

    rows = [
        {
            "index": state.index,
            "confirmed_at_ms": state.confirmed_at_ms,
            "structure": state.structure,
            "pattern": state.pattern,
            "reversal": state.reversal,
            "relation": state.relation,
            "bos": state.bos,
            "choch": state.choch,
            "ownership": state.ownership,
            "support": state.support,
            "resistance": state.resistance,
            "persistence": state.persistence,
            "strength": state.strength,
            "quality": state.quality,
            "retracement": state.retracement,
            "impulse": state.impulse,
        }
        for state in states
    ]
    return pd.DataFrame(rows, columns=list(STATE_COLUMNS))


def _swings_by_bar(swings: tuple[Swing, ...] | list[Swing], frame: pd.DataFrame) -> dict[int, tuple[Swing, ...]]:
    available = frame["available_at_ms"].to_numpy(dtype="int64")
    count = len(frame)
    ordered = sorted(swings, key=lambda swing: (swing.confirm_index, swing.pivot_index, swing.confirmed_at_ms))
    grouped: dict[int, list[Swing]] = {}
    for swing in ordered:
        if not isinstance(swing, Swing):
            raise StructureError("swings must be Swing records")
        index = _bar_index(swing.confirm_index, "confirmation", count)
        if int(swing.confirmed_at_ms) != int(available[index]):
            raise StructureError("a swing confirmation time must be that candle's close")
        pivot = _bar_index(swing.pivot_index, "pivot", count)
        if pivot > index:
            raise StructureError("a swing pivot must be on or before its confirmation candle")
        grouped.setdefault(index, []).append(swing)
    return {index: tuple(items) for index, items in grouped.items()}


def _bar_index(value: object, name: str, count: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise StructureError(f"a swing {name} must land on a candle in the series")
    index = int(value)
    if not 0 <= index < count:
        raise StructureError(f"a swing {name} must land on a candle in the series")
    return index
