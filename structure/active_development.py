"""Point-in-time features for the developing (unconfirmed) swing leg."""

from __future__ import annotations

from collections import deque

import numpy as np

from structure.swing_detector import _cleared, _known_atr, _seed_high, _seed_low, _seek_sides

ACTIVE_DEVELOPMENT_COLUMNS = (
    "active_leg_atr",
    "active_leg_age",
    "active_leg_velocity",
    "active_leg_acceleration",
    "active_leg_efficiency",
    "active_extreme_age",
    "active_reversal_ratio",
    "active_leg_vs_previous",
    "active_age_vs_median",
    "distance_to_same_side_pivot",
    "same_side_breakout",
    "confirmation_progress",
)

_MEDIAN_HISTORY = 20


def active_development_columns(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    atr_multiple: float,
) -> dict[str, np.ndarray]:
    """One array per feature, aligned to ``close``."""

    count = int(close.size)

    def width(price: float, atr_value: float) -> float:
        if not np.isfinite(atr_value) or atr_value <= 0:
            return float("nan")
        return float(atr_multiple) * float(atr_value)

    out = {name: np.zeros(count, dtype=np.float64) for name in ACTIVE_DEVELOPMENT_COLUMNS}

    mode = "seek"
    high_price: float | None = None
    low_price: float | None = None
    high_index = 0
    low_index = 0
    high_atr = float("nan")
    low_atr = float("nan")

    leg_start_index = 0
    leg_start_price = 0.0
    leg_direction = 0

    prev_high_pivot: float | None = None
    prev_low_pivot: float | None = None
    previous_leg_magnitude = float("nan")
    leg_durations: deque[int] = deque(maxlen=_MEDIAN_HISTORY)

    prev_velocity = 0.0

    def remember_high(index: int, price: float | None = None) -> None:
        nonlocal high_price, high_index, high_atr
        high_price = float(high[index] if price is None else price)
        high_index = index
        high_atr = float(atr[index])

    def remember_low(index: int, price: float | None = None) -> None:
        nonlocal low_price, low_index, low_atr
        low_price = float(low[index] if price is None else price)
        low_index = index
        low_atr = float(atr[index])

    def complete_leg(confirm_index: int) -> None:
        nonlocal previous_leg_magnitude
        if leg_direction == 0:
            return
        duration = confirm_index - leg_start_index
        magnitude = abs(_leg_net(close[confirm_index], leg_direction, leg_start_price))
        if duration > 0 and magnitude > 0:
            leg_durations.append(duration)
        previous_leg_magnitude = magnitude

    def begin_up_leg(pivot_index: int, pivot_price: float) -> None:
        nonlocal mode, leg_start_index, leg_start_price, leg_direction, prev_low_pivot
        prev_low_pivot = pivot_price
        leg_start_index = pivot_index
        leg_start_price = pivot_price
        leg_direction = 1
        mode = "up"

    def begin_down_leg(pivot_index: int, pivot_price: float) -> None:
        nonlocal mode, leg_start_index, leg_start_price, leg_direction, prev_high_pivot
        prev_high_pivot = pivot_price
        leg_start_index = pivot_index
        leg_start_price = pivot_price
        leg_direction = -1
        mode = "down"

    for index in range(count):
        if high_price is None or low_price is None:
            remember_high(index)
            remember_low(index)
            _write_neutral(out, index)
            continue

        if mode == "seek":
            if high[index] > high_price:
                remember_high(index)
            if low[index] < low_price:
                remember_low(index)
            up, down = _seek_sides(
                close[index],
                high_price,
                _known_atr(high_atr, atr[index]),
                low_price,
                _known_atr(low_atr, atr[index]),
                width,
            )
            if up:
                complete_leg(index)
                begin_up_leg(low_index, low_price)
                _seed_high(index, low_index, high, close, atr, remember_high)
            elif down:
                complete_leg(index)
                begin_down_leg(high_index, high_price)
                _seed_low(index, high_index, low, close, atr, remember_low)

        elif mode == "up":
            if high[index] > high_price:
                remember_high(index)
            rev_width = width(high_price, _known_atr(high_atr, atr[index]))
            if _cleared(high_price - close[index], rev_width):
                complete_leg(index)
                begin_down_leg(high_index, high_price)
                _seed_low(index, high_index, low, close, atr, remember_low)

        else:  # down
            if low[index] < low_price:
                remember_low(index)
            rev_width = width(low_price, _known_atr(low_atr, atr[index]))
            if _cleared(close[index] - low_price, rev_width):
                complete_leg(index)
                begin_up_leg(low_index, low_price)
                _seed_high(index, low_index, high, close, atr, remember_high)

        prev_velocity = _fill_bar(
            out,
            index,
            close,
            atr,
            leg_direction,
            leg_start_index,
            leg_start_price,
            high_price,
            high_index,
            low_price,
            low_index,
            high_atr,
            low_atr,
            width,
            prev_high_pivot,
            prev_low_pivot,
            previous_leg_magnitude,
            leg_durations,
            prev_velocity,
        )

    return out


def _leg_net(price: float, direction: int, origin: float) -> float:
    if direction == 1:
        return price - origin
    if direction == -1:
        return origin - price
    return 0.0


def _write_neutral(out: dict[str, np.ndarray], index: int) -> None:
    for name in ACTIVE_DEVELOPMENT_COLUMNS:
        out[name][index] = 0.0


def _fill_bar(
    out: dict[str, np.ndarray],
    index: int,
    close: np.ndarray,
    atr: np.ndarray,
    leg_direction: int,
    leg_start_index: int,
    leg_start_price: float,
    high_price: float,
    high_index: int,
    low_price: float,
    low_index: int,
    high_atr: float,
    low_atr: float,
    width,
    prev_high_pivot: float | None,
    prev_low_pivot: float | None,
    previous_leg_magnitude: float,
    leg_durations: deque[int],
    prev_velocity: float,
) -> float:
    price = float(close[index])
    atr_now = float(atr[index])
    if leg_direction == 0 or not np.isfinite(atr_now) or atr_now <= 0:
        _write_neutral(out, index)
        return 0.0

    net = _leg_net(price, leg_direction, leg_start_price)
    leg_age = float(max(0, index - leg_start_index))
    age_div = max(1.0, leg_age)

    if leg_direction == 1:
        extreme_age = float(max(0, index - high_index))
        rev_w = width(high_price, _known_atr(high_atr, atr_now))
        pullback = high_price - price
        same_pivot = prev_high_pivot
        breakout = 1.0 if same_pivot is not None and price > same_pivot else 0.0
        dist_pivot = (same_pivot - price) / atr_now if same_pivot is not None else 0.0
    else:
        extreme_age = float(max(0, index - low_index))
        rev_w = width(low_price, _known_atr(low_atr, atr_now))
        pullback = price - low_price
        same_pivot = prev_low_pivot
        breakout = 1.0 if same_pivot is not None and price < same_pivot else 0.0
        dist_pivot = (price - same_pivot) / atr_now if same_pivot is not None else 0.0

    segment = close[leg_start_index : index + 1]
    total_path = float(np.abs(np.diff(segment)).sum()) if segment.size >= 2 else 0.0
    efficiency = abs(net) / total_path if total_path > 1e-12 else 0.0

    velocity = net / age_div
    acceleration = velocity - prev_velocity
    leg_atr = net / atr_now
    confirm_prog = (
        float(np.clip(pullback / rev_w, 0.0, 2.0))
        if np.isfinite(rev_w) and rev_w > 0
        else 0.0
    )

    if leg_durations:
        median_age = float(np.median(np.fromiter(leg_durations, dtype=np.float64)))
        age_vs_median = leg_age / median_age if median_age > 0 else 0.0
    else:
        age_vs_median = 0.0

    vs_previous = (
        abs(net) / previous_leg_magnitude
        if np.isfinite(previous_leg_magnitude) and previous_leg_magnitude > 1e-12
        else 0.0
    )

    out["active_leg_atr"][index] = leg_atr
    out["active_leg_age"][index] = leg_age
    out["active_leg_velocity"][index] = velocity
    out["active_leg_acceleration"][index] = acceleration
    out["active_leg_efficiency"][index] = efficiency
    out["active_extreme_age"][index] = extreme_age
    out["active_reversal_ratio"][index] = confirm_prog
    out["confirmation_progress"][index] = confirm_prog
    out["distance_to_same_side_pivot"][index] = dist_pivot
    out["same_side_breakout"][index] = breakout
    out["active_leg_vs_previous"][index] = vs_previous
    out["active_age_vs_median"][index] = age_vs_median
    return velocity