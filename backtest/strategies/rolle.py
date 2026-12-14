"""RollE baseline.

A full direction stack arms on an exclusive opposite forward roll: a bull
stack arms on a new low, and a bear stack arms on a new high. The arm drops
when that stack ends. A later bar confirms when its body sits beyond the
fast EMA and an earlier armed bar in this attempt already printed phase T.
Phase on a full stack is T when the past-only roll density clears 0.25, and
C otherwise.

The fill is the next open. The stop is ``stop_atr`` times ATR(14) at the
confirm bar, and the target is ``target_r`` times that distance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.errors import BacktestError
from backtest.events import Bar, Signal
from features.indicators import atr, ema
from features.ribbon import RIBBON_LENGTHS, direction_stack

ROLLE_VERSION = "1.0.0"
DENSITY_WINDOW = 8
DENSITY_TAU = 0.25
DENSITY_KAPPA = 1.0
FAST_LENGTH = 14
ATR_LENGTH = 14

Label = str | None


class RollE:
    """First baseline strategy. One T1 signal per confirmed arm."""

    name = "rolle"
    version = ROLLE_VERSION

    def __init__(
        self,
        *,
        stop_atr: float = 1.5,
        target_r: float = 2.0,
        partial_fraction: float = 0.0,
        partial_r: float = 1.0,
    ) -> None:
        if stop_atr <= 0 or target_r <= 0:
            raise BacktestError("RollE stop_atr and target_r must be positive")
        if not 0 <= partial_fraction < 1 or partial_r <= 0:
            raise BacktestError("RollE partials must use a fraction in [0, 1) and a positive R")
        self.stop_atr = float(stop_atr)
        self.target_r = float(target_r)
        self.partial_fraction = float(partial_fraction)
        self.partial_r = float(partial_r)
        self._signals: list[Signal | None] = []

    def bind(self, candles: pd.DataFrame) -> None:
        if candles is None or len(candles) == 0:
            self._signals = []
            return
        open_ = candles["open"].to_numpy(dtype=np.float64)
        high = candles["high"].to_numpy(dtype=np.float64)
        low = candles["low"].to_numpy(dtype=np.float64)
        close = candles["close"].to_numpy(dtype=np.float64)
        labels = stack_labels(close)
        fwd_h, fwd_l = forward_flags(high, low, labels)
        letters = phase_letters(fwd_h, fwd_l, labels)
        fast = ema(close, FAST_LENGTH)
        ranges = atr(high, low, close, ATR_LENGTH)
        marks = arm_marks(labels, fwd_h, fwd_l, letters, open_, close, fast)
        signals: list[Signal | None] = [None] * len(close)
        for index, mark in enumerate(marks):
            if mark != "T1":
                continue
            distance = self.stop_atr * float(ranges[index])
            if not np.isfinite(distance) or distance <= 0:
                continue
            side = "long" if labels[index] == "bull" else "short"
            signals[index] = Signal(
                side=side,
                stop_distance=distance,
                target_r=self.target_r,
                partial_fraction=self.partial_fraction,
                partial_r=self.partial_r,
                name=self.name,
            )
        self._signals = signals

    def on_close(self, index: int, bar: Bar) -> Signal | None:
        del bar
        if index < 0 or index >= len(self._signals):
            return None
        return self._signals[index]


def stack_labels(close: np.ndarray) -> list[Label]:
    """``bull`` or ``bear`` on a full direction stack, ``mixed`` when the ribbon is up, else ``None``."""

    columns = [ema(close, length) for length in RIBBON_LENGTHS]
    width = len(RIBBON_LENGTHS)
    labels: list[Label] = []
    for index in range(len(close)):
        emas = [float(columns[slot][index]) for slot in range(width)]
        if any(not np.isfinite(value) for value in emas):
            labels.append(None)
            continue
        side, strength = direction_stack(emas)
        if strength == width and side in ("bull", "bear"):
            labels.append(side)
        else:
            labels.append("mixed")
    return labels


def forward_flags(
    high: np.ndarray,
    low: np.ndarray,
    labels: list[Label],
) -> tuple[np.ndarray, np.ndarray]:
    """Forward roll inside each stack block. The seed bar prints both sides."""

    count = len(labels)
    fwd_h = np.zeros(count, dtype=bool)
    fwd_l = np.zeros(count, dtype=bool)
    index = 0
    while index < count:
        if labels[index] is None:
            index += 1
            continue
        start = index
        label = labels[index]
        index += 1
        while index < count and labels[index] == label:
            index += 1
        highest = float(high[start])
        lowest = float(low[start])
        fwd_h[start] = True
        fwd_l[start] = True
        for cursor in range(start + 1, index):
            if high[cursor] > highest:
                highest = float(high[cursor])
                fwd_h[cursor] = True
            if low[cursor] < lowest:
                lowest = float(low[cursor])
                fwd_l[cursor] = True
    return fwd_h, fwd_l


def phase_letters(
    fwd_h: np.ndarray,
    fwd_l: np.ndarray,
    labels: list[Label],
) -> list[str]:
    """Full-stack density letter. T when the score clears the threshold, otherwise C."""

    letters = [""] * len(labels)
    half = max(1, DENSITY_WINDOW // 2)
    index = 0
    while index < len(labels):
        label = labels[index]
        if label not in ("bull", "bear"):
            index += 1
            continue
        start = index
        index += 1
        while index < len(labels) and labels[index] == label:
            index += 1
        for cursor in range(start, index):
            left = max(start, cursor - half)
            highs = 0
            lows = 0
            for probe in range(left, cursor + 1):
                bull, bear = _mass(bool(fwd_h[probe]), bool(fwd_l[probe]))
                highs += bull
                lows += bear
            span = cursor - left + 1
            score = _density_score(highs, lows, span, label)
            letters[cursor] = "T" if score >= DENSITY_TAU else "C"
    return letters


def arm_marks(
    labels: list[Label],
    fwd_h: np.ndarray,
    fwd_l: np.ndarray,
    letters: list[str],
    open_: np.ndarray,
    close: np.ndarray,
    fast: np.ndarray,
) -> list[str | None]:
    """R1 arms the attempt. T1 confirms it. A broken stack clears the arm."""

    marks: list[str | None] = [None] * len(labels)
    armed: str | None = None
    saw_t = False
    for index, label in enumerate(labels):
        phase = letters[index] or "?"
        full_side = label if label in ("bull", "bear") else None
        if armed is not None:
            saw_t_prior = saw_t
            if phase == "T":
                saw_t = True
            if full_side != armed:
                armed = None
                saw_t = False
            elif _body_beyond(open_[index], close[index], fast[index], armed) and saw_t_prior and phase in ("T", "C"):
                marks[index] = "T1"
                armed = None
                saw_t = False
                continue
        if full_side is None or not _opposite(full_side, bool(fwd_h[index]), bool(fwd_l[index])):
            continue
        marks[index] = "R1"
        armed = full_side
        saw_t = phase == "T"
    return marks


def _mass(fwd_h: bool, fwd_l: bool) -> tuple[int, int]:
    if fwd_h and not fwd_l:
        return 1, 0
    if fwd_l and not fwd_h:
        return 0, 1
    return 0, 0


def _density_score(highs: int, lows: int, span: int, side: str) -> float:
    if span <= 0:
        return 0.0
    same = highs if side == "bull" else lows
    opposite = lows if side == "bull" else highs
    return same / span - DENSITY_KAPPA * opposite / span


def _opposite(side: str, fwd_h: bool, fwd_l: bool) -> bool:
    if side == "bull":
        return fwd_l and not fwd_h
    if side == "bear":
        return fwd_h and not fwd_l
    return False


def _body_beyond(open_: float, close: float, fast: float, side: str) -> bool:
    if not np.isfinite(fast):
        return False
    if side == "bull":
        return min(open_, close) > fast
    if side == "bear":
        return max(open_, close) < fast
    return False
