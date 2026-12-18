"""Causal features from confirmed swing relation history."""

from __future__ import annotations

from collections import deque

import numpy as np

from ml.swing_classifier.calibrate import NAMED_RELATIONS
from structure.classifier import regime, swing_relation

SWING_HISTORY_COLUMNS = (
    "swing_relation_lag_2",
    "swing_relation_lag_3",
    "swing_relation_lag_4",
    "hh_ratio_10",
    "hl_ratio_10",
    "lh_ratio_10",
    "ll_ratio_10",
    "higher_high_streak",
    "lower_low_streak",
    "structure_transition_rate",
    "continuation_ratio",
    "swing_magnitude_trend",
    "swing_duration_trend",
)

_RELATION_CODE = {name: float(index + 1) for index, name in enumerate(NAMED_RELATIONS)}
_NAMED = frozenset(NAMED_RELATIONS)
_CONTINUATION_PAIRS = frozenset({("HH", "HL"), ("HL", "HH"), ("LL", "LH"), ("LH", "LL")})
_WINDOW = 10
_TREND_WINDOW = 5


def _encode_relation(name: str) -> float:
    if name in _RELATION_CODE:
        return _RELATION_CODE[name]
    return 0.0


def _lag_value(named: deque[str], lag: int) -> float:
    if len(named) < lag:
        return 0.0
    return _encode_relation(named[-lag])


def _ratio(named: deque[str], label: str) -> float:
    if not named:
        return 0.0
    window = list(named)[-_WINDOW:]
    return float(sum(1 for item in window if item == label)) / float(_WINDOW)


def _high_streak(relations: deque[str], directions: deque[str]) -> float:
    streak = 0.0
    for relation, direction in zip(reversed(relations), reversed(directions)):
        if direction != "up":
            continue
        if relation == "HH":
            streak += 1.0
        else:
            break
    return streak


def _low_streak(relations: deque[str], directions: deque[str]) -> float:
    streak = 0.0
    for relation, direction in zip(reversed(relations), reversed(directions)):
        if direction != "down":
            continue
        if relation == "LL":
            streak += 1.0
        else:
            break
    return streak


def _continuation_ratio(named: deque[str]) -> float:
    items = [name for name in named if name in _NAMED]
    if len(items) < 2:
        return 0.0
    pairs = list(zip(items[:-1], items[1:]))[-_WINDOW:]
    hits = sum(1 for pair in pairs if pair in _CONTINUATION_PAIRS)
    return float(hits) / float(max(len(pairs), 1))


def _transition_rate(regimes: deque[str]) -> float:
    if len(regimes) < 2:
        return 0.0
    window = list(regimes)[-_WINDOW:]
    changes = sum(1 for left, right in zip(window[:-1], window[1:]) if left != right)
    return float(changes) / float(max(len(window) - 1, 1))


def _slope(values: deque[float]) -> float:
    series = [value for value in values if np.isfinite(value)]
    if len(series) < 2:
        return 0.0
    tail = series[-_TREND_WINDOW:]
    if len(tail) < 2:
        return 0.0
    x = np.arange(len(tail), dtype=np.float64)
    y = np.asarray(tail, dtype=np.float64)
    x_mean = x.mean()
    y_mean = y.mean()
    denom = np.sum((x - x_mean) ** 2)
    if denom <= 0:
        return 0.0
    return float(np.sum((x - x_mean) * (y - y_mean)) / denom)


def swing_history_columns(
    count: int,
    relations: np.ndarray,
    confirms: np.ndarray,
    directions: np.ndarray,
    magnitudes: np.ndarray,
    atr: np.ndarray,
) -> dict[str, np.ndarray]:
    """One array per feature, aligned to bar index."""

    if count < 0:
        raise ValueError("count cannot be negative")
    relations = np.asarray(relations, dtype=object)
    confirms = np.asarray(confirms, dtype=np.int64)
    directions = np.asarray(directions, dtype=object)
    magnitudes = np.asarray(magnitudes, dtype=np.float64)
    atr = np.asarray(atr, dtype=np.float64)
    swing_count = int(confirms.size)

    out = {name: np.zeros(count, dtype=np.float64) for name in SWING_HISTORY_COLUMNS}
    if count == 0:
        return out

    named: deque[str] = deque(maxlen=_WINDOW)
    all_relations: deque[str] = deque(maxlen=_WINDOW * 2)
    all_directions: deque[str] = deque(maxlen=_WINDOW * 2)
    regimes: deque[str] = deque(maxlen=_WINDOW)
    leg_atr: deque[float] = deque(maxlen=_TREND_WINDOW)
    leg_durations: deque[float] = deque(maxlen=_TREND_WINDOW)

    last_high_relation = ""
    last_low_relation = ""
    previous_confirm: int | None = None

    swing_index = 0

    def apply_swing(index: int) -> None:
        nonlocal last_high_relation, last_low_relation, previous_confirm
        relation = str(relations[index])
        direction = str(directions[index])
        confirm = int(confirms[index])
        magnitude = float(magnitudes[index])
        width = float(atr[confirm]) if 0 <= confirm < atr.size else float("nan")

        if direction == "up":
            last_high_relation = relation or last_high_relation
        elif direction == "down":
            last_low_relation = relation or last_low_relation

        all_relations.append(relation)
        all_directions.append(direction)
        if relation in _NAMED:
            named.append(relation)

        if last_high_relation or last_low_relation:
            regimes.append(regime(last_high_relation, last_low_relation))

        if previous_confirm is not None:
            gap = float(confirm - previous_confirm)
            if gap > 0:
                leg_durations.append(gap)
        previous_confirm = confirm

        if np.isfinite(width) and width > 0 and np.isfinite(magnitude):
            leg_atr.append(magnitude / width)

    for bar in range(count):
        while swing_index < swing_count and int(confirms[swing_index]) <= bar:
            apply_swing(swing_index)
            swing_index += 1

        out["swing_relation_lag_2"][bar] = _lag_value(named, 2)
        out["swing_relation_lag_3"][bar] = _lag_value(named, 3)
        out["swing_relation_lag_4"][bar] = _lag_value(named, 4)
        out["hh_ratio_10"][bar] = _ratio(named, "HH")
        out["hl_ratio_10"][bar] = _ratio(named, "HL")
        out["lh_ratio_10"][bar] = _ratio(named, "LH")
        out["ll_ratio_10"][bar] = _ratio(named, "LL")
        out["higher_high_streak"][bar] = _high_streak(all_relations, all_directions)
        out["lower_low_streak"][bar] = _low_streak(all_relations, all_directions)
        out["structure_transition_rate"][bar] = _transition_rate(regimes)
        out["continuation_ratio"][bar] = _continuation_ratio(named)
        out["swing_magnitude_trend"][bar] = _slope(leg_atr)
        out["swing_duration_trend"][bar] = _slope(leg_durations)

    return out


def swing_history_from_swings(count: int, swings, atr: np.ndarray) -> dict[str, np.ndarray]:
    """Build history features from directional-change swings."""

    ordered = tuple(sorted(swings, key=lambda swing: (swing.confirm_index, swing.pivot_index, swing.direction)))
    relations: list[str] = []
    previous_high: float | None = None
    previous_low: float | None = None
    for swing in ordered:
        if swing.direction == "up":
            relations.append(swing_relation("up", swing.pivot_price, previous_high))
            previous_high = swing.pivot_price
        elif swing.direction == "down":
            relations.append(swing_relation("down", swing.pivot_price, previous_low))
            previous_low = swing.pivot_price
        else:
            relations.append("")
    return swing_history_columns(
        count,
        np.asarray(relations, dtype=object),
        np.asarray([swing.confirm_index for swing in ordered], dtype=np.int64),
        np.asarray([swing.direction for swing in ordered], dtype=object),
        np.asarray([swing.magnitude for swing in ordered], dtype=np.float64),
        atr,
    )