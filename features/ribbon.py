"""Ribbon features: direction stack, trend stack, phase, spread, and leap.

The twelve lengths and the stack rules match the structure ribbon. A bar is
ready once the slowest average has its SMA seed. Phase is the envelope
relation of the direction stack to the trend stack. Leap is the signed stack
jump on the bar that relation changes, and 0 on every other ready bar.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from features.indicators import ema

RIBBON_LENGTHS: tuple[int, ...] = (14, 19, 26, 35, 48, 65, 88, 120, 163, 221, 300, 400)

ENVELOPE_CODE = {
    "same": 0.0,
    "d_above": 1.0,
    "t_above": 2.0,
    "d_wraps": 3.0,
    "t_wraps": 4.0,
    "overlap": 5.0,
}


def ribbon_features(close: np.ndarray, atr: np.ndarray) -> dict[str, np.ndarray]:
    """One row of ribbon state per close. Missing until every ribbon EMA exists."""

    close = np.asarray(close, dtype=np.float64)
    atr = np.asarray(atr, dtype=np.float64)
    columns = [ema(close, length) for length in RIBBON_LENGTHS]
    n = close.size
    m = len(RIBBON_LENGTHS)
    dstack = np.full(n, np.nan)
    tstack = np.full(n, np.nan)
    phase = np.full(n, np.nan)
    phase_stack = np.full(n, np.nan)
    spread = np.full(n, np.nan)
    ready = np.zeros(n, dtype=bool)
    envelope = np.full(n, np.nan)
    for i in range(n):
        emas = [float(columns[k][i]) for k in range(m)]
        if any(not np.isfinite(value) for value in emas):
            continue
        d_side, d_strength = _direction_stack(emas)
        t_side, t_strength = _trend_stack(emas)
        d_signed = _signed(d_side, d_strength)
        t_signed = _signed(t_side, t_strength)
        relation = ribbon_envelope(emas, d_strength, t_strength)
        dstack[i] = d_signed
        tstack[i] = t_signed
        envelope[i] = ENVELOPE_CODE[relation]
        phase[i] = envelope[i]
        if d_strength == m and d_side == "bull":
            phase_stack[i] = 1.0
        elif d_strength == m and d_side == "bear":
            phase_stack[i] = -1.0
        else:
            phase_stack[i] = 0.0
        if np.isfinite(atr[i]) and atr[i] > 0:
            spread[i] = (max(emas) - min(emas)) / float(atr[i])
        ready[i] = True
    leap_d, leap_t = signed_leaps(ready, envelope, dstack, tstack)
    return {
        "dstack": dstack,
        "tstack": tstack,
        "phase": phase,
        "phase_stack": phase_stack,
        "spread": spread,
        "leap_d": leap_d,
        "leap_t": leap_t,
    }


def signed_leaps(
    ready: np.ndarray,
    envelope: np.ndarray,
    d_signed: np.ndarray,
    t_signed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Leap on an envelope change. A not-ready bar clears the previous envelope."""

    leap_d = np.full(len(ready), np.nan)
    leap_t = np.full(len(ready), np.nan)
    prev_env: float | None = None
    prev_d: float | None = None
    prev_t: float | None = None
    for i, is_ready in enumerate(ready):
        if not is_ready:
            prev_env = prev_d = prev_t = None
            continue
        env = float(envelope[i])
        d_value = float(d_signed[i])
        t_value = float(t_signed[i])
        if prev_env is not None and env != prev_env:
            leap_d[i] = d_value - prev_d
            leap_t[i] = t_value - prev_t
        else:
            leap_d[i] = 0.0
            leap_t[i] = 0.0
        prev_env, prev_d, prev_t = env, d_value, t_value
    return leap_d, leap_t


def ribbon_envelope(emas: Sequence[float], d_strength: int, t_strength: int) -> str:
    """Relation of the direction-stack band to the trend-stack band."""

    count = len(emas)
    if count == 0:
        return "overlap"
    d_count = max(1, min(count, int(d_strength)))
    t_count = max(1, min(count, int(t_strength)))
    d_vals = emas[:d_count]
    t_vals = emas[count - t_count :]
    d_hi, d_lo = max(d_vals), min(d_vals)
    t_hi, t_lo = max(t_vals), min(t_vals)
    span = max(d_hi, t_hi) - min(d_lo, t_lo)
    eps = max(1e-9, abs(span) * 1e-6)
    if abs(d_hi - t_hi) <= eps and abs(d_lo - t_lo) <= eps:
        return "same"
    if d_lo >= t_hi - eps:
        return "d_above"
    if t_lo >= d_hi - eps:
        return "t_above"
    if d_lo <= t_lo + eps and d_hi >= t_hi - eps:
        return "d_wraps"
    if t_lo <= d_lo + eps and t_hi >= d_hi - eps:
        return "t_wraps"
    return "overlap"


def direction_stack(values: Sequence[float]) -> tuple[str, int]:
    """Fast-to-slow prefix depth. Bullish means each longer average sits below the shorter one.

    A tie in prefix length is bullish. Depth 12 is a full stack.
    """

    return _direction_stack(values)


def _direction_stack(values: Sequence[float]) -> tuple[str, int]:
    bull = _prefix(values, descending=True)
    bear = _prefix(values, descending=False)
    if bull >= bear:
        return "bull", bull
    return "bear", bear


def _trend_stack(values: Sequence[float]) -> tuple[str, int]:
    """Slow-to-fast prefix. Bullish means each shorter average sits above the longer one."""

    bull = 1
    bear = 1
    for i in range(len(values) - 1, 0, -1):
        if values[i - 1] > values[i]:
            bull += 1
        else:
            break
    for i in range(len(values) - 1, 0, -1):
        if values[i - 1] < values[i]:
            bear += 1
        else:
            break
    if bull >= bear:
        return "bull", bull
    return "bear", bear


def _prefix(values: Sequence[float], descending: bool) -> int:
    depth = 1
    for i in range(len(values) - 1):
        ordered = values[i] > values[i + 1] if descending else values[i] < values[i + 1]
        if not ordered:
            break
        depth += 1
    return depth


def _signed(side: str, strength: int) -> float:
    return float(strength) if side == "bull" else -float(strength)
