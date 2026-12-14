"""Swing structure, causal by a confirmation delay.

A fractal extreme at bar ``p`` is confirmed on bar ``p + right``, when the
``right`` newer bars have closed and none of them took out the extreme.
HH/HL/LH/LL compare that extreme with the previous confirmed extreme of the
same kind. Break of structure uses the swing that was already confirmed
before the current bar, so a swing born on this bar cannot break itself.
Support is the latest confirmed swing low. Resistance is the latest
confirmed swing high. Distances are in ATR units and are positive while
price sits above support and below resistance.
"""

from __future__ import annotations

import numpy as np


def structure_features(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    *,
    left: int,
    right: int,
) -> dict[str, np.ndarray]:
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    atr = np.asarray(atr, dtype=np.float64)
    n = close.size
    swing_high = np.zeros(n, dtype=np.float64)
    swing_low = np.zeros(n, dtype=np.float64)
    hh = np.zeros(n, dtype=np.float64)
    hl = np.zeros(n, dtype=np.float64)
    lh = np.zeros(n, dtype=np.float64)
    ll = np.zeros(n, dtype=np.float64)
    bos_up = np.zeros(n, dtype=np.float64)
    bos_down = np.zeros(n, dtype=np.float64)
    support_dist = np.full(n, np.nan)
    resistance_dist = np.full(n, np.nan)

    active_high: float | None = None
    active_low: float | None = None
    previous_high: float | None = None
    previous_low: float | None = None
    high_broken = False
    low_broken = False

    for i in range(n):
        if active_high is not None and not high_broken and close[i] > active_high:
            bos_up[i] = 1.0
            high_broken = True
        if active_low is not None and not low_broken and close[i] < active_low:
            bos_down[i] = 1.0
            low_broken = True

        pivot = i - right
        confirmed_high: float | None = None
        confirmed_low: float | None = None
        if pivot >= left:
            if _is_strict_high(high, pivot, left, i):
                confirmed_high = float(high[pivot])
            if _is_strict_low(low, pivot, left, i):
                confirmed_low = float(low[pivot])

        if confirmed_high is not None:
            swing_high[i] = 1.0
            if previous_high is not None and confirmed_high > previous_high:
                hh[i] = 1.0
            elif previous_high is not None and confirmed_high < previous_high:
                lh[i] = 1.0
            previous_high = confirmed_high
            active_high = confirmed_high
            high_broken = False
        if confirmed_low is not None:
            swing_low[i] = 1.0
            if previous_low is not None and confirmed_low > previous_low:
                hl[i] = 1.0
            elif previous_low is not None and confirmed_low < previous_low:
                ll[i] = 1.0
            previous_low = confirmed_low
            active_low = confirmed_low
            low_broken = False

        if active_low is not None and np.isfinite(atr[i]) and atr[i] > 0:
            support_dist[i] = (close[i] - active_low) / atr[i]
        if active_high is not None and np.isfinite(atr[i]) and atr[i] > 0:
            resistance_dist[i] = (active_high - close[i]) / atr[i]

    return {
        "swing_high": swing_high,
        "swing_low": swing_low,
        "hh": hh,
        "hl": hl,
        "lh": lh,
        "ll": ll,
        "bos_up": bos_up,
        "bos_down": bos_down,
        "support_dist": support_dist,
        "resistance_dist": resistance_dist,
    }


def _is_strict_high(high: np.ndarray, pivot: int, left: int, confirm: int) -> bool:
    price = high[pivot]
    return bool(price > np.max(high[pivot - left : pivot]) and price > np.max(high[pivot + 1 : confirm + 1]))


def _is_strict_low(low: np.ndarray, pivot: int, left: int, confirm: int) -> bool:
    price = low[pivot]
    return bool(price < np.min(low[pivot - left : pivot]) and price < np.min(low[pivot + 1 : confirm + 1]))
