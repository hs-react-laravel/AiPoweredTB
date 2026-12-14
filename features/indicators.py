"""Causal indicators.

EMAs seed with a simple average, matching the ribbon. Wilder smoothers
(RSI, ATR, and the MACD signal) seed the same way and then use
``(previous * (length - 1) + value) / length``. A value at index ``i``
uses closes through ``i`` only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from features.errors import FeatureError


def ema(values: np.ndarray, length: int) -> np.ndarray:
    """SMA-seeded EMA. Empty until ``length`` finite inputs have been seen."""

    return _smooth(values, length, 2.0 / (length + 1))


def rsi(close: np.ndarray, length: int) -> np.ndarray:
    """Wilder RSI. The first value sits on the bar that completes ``length`` changes."""

    _require_length(length, "rsi length")
    close = np.asarray(close, dtype=np.float64)
    out = np.full(close.shape, np.nan)
    if close.size <= length:
        return out
    delta = np.diff(close)
    gain = np.clip(delta, 0.0, None)
    loss = np.clip(-delta, 0.0, None)
    avg_gain = float(np.mean(gain[:length]))
    avg_loss = float(np.mean(loss[:length]))
    out[length] = _rsi_value(avg_gain, avg_loss)
    for i in range(length, gain.size):
        avg_gain = (avg_gain * (length - 1) + float(gain[i])) / length
        avg_loss = (avg_loss * (length - 1) + float(loss[i])) / length
        out[i + 1] = _rsi_value(avg_gain, avg_loss)
    return out


def macd(
    close: np.ndarray,
    fast: int,
    slow: int,
    signal: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MACD line, signal, and histogram. The signal seeds on the first finite line values."""

    line = ema(close, fast) - ema(close, slow)
    signal_line = ema(line, signal)
    hist = line - signal_line
    return line, signal_line, hist


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int) -> np.ndarray:
    """Wilder ATR. The first true range is the bar's own high minus low."""

    _require_length(length, "atr length")
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    true_range = np.empty(close.shape, dtype=np.float64)
    true_range[0] = high[0] - low[0]
    if close.size > 1:
        span = high[1:] - low[1:]
        from_high = np.abs(high[1:] - close[:-1])
        from_low = np.abs(low[1:] - close[:-1])
        true_range[1:] = np.maximum(span, np.maximum(from_high, from_low))
    return _smooth(true_range, length, 1.0 / length)


def volume_ratio(volume: np.ndarray, window: int) -> np.ndarray:
    """Volume divided by its trailing simple average. Zero average becomes missing."""

    _require_length(window, "volume window")
    volume = np.asarray(volume, dtype=np.float64)
    average = _rolling_mean(volume, window)
    out = np.full(volume.shape, np.nan)
    ok = np.isfinite(average) & (average > 0)
    out[ok] = volume[ok] / average[ok]
    return out


def realized_volatility(close: np.ndarray, window: int) -> np.ndarray:
    """Sample standard deviation of the last ``window`` log returns."""

    _require_length(window, "vol window")
    close = np.asarray(close, dtype=np.float64)
    log_return = np.full(close.shape, np.nan)
    if close.size > 1:
        log_return[1:] = np.log(close[1:] / close[:-1])
    return _rolling_std(log_return, window, ddof=1)


def momentum(close: np.ndarray, length: int) -> np.ndarray:
    """Close-to-close rate of change over ``length`` bars."""

    _require_length(length, "momentum length")
    close = np.asarray(close, dtype=np.float64)
    out = np.full(close.shape, np.nan)
    if close.size <= length:
        return out
    base = close[:-length]
    ok = np.isfinite(base) & (base > 0) & np.isfinite(close[length:])
    out[length:] = np.where(ok, close[length:] / base - 1.0, np.nan)
    return out


def indicator_features(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    *,
    ema_length: int,
    rsi_length: int,
    macd_fast: int,
    macd_slow: int,
    macd_signal: int,
    atr_length: int,
    volume_window: int,
    vol_window: int,
    momentum_length: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Scale-free indicator columns, plus the ATR series the other blocks divide by."""

    range_ = atr(high, low, close, atr_length)
    _line, _signal, hist = macd(close, macd_fast, macd_slow, macd_signal)
    return {
        "ema_dist": _divide(close - ema(close, ema_length), range_),
        "rsi": rsi(close, rsi_length),
        "macd_hist": _divide(hist, range_),
        "atr_pct": range_ / close,
        "volume_ratio": volume_ratio(volume, volume_window),
        "realized_vol": realized_volatility(close, vol_window),
        "momentum": momentum(close, momentum_length),
    }, range_


def _divide(numer: np.ndarray, denom: np.ndarray) -> np.ndarray:
    out = np.full(np.shape(numer), np.nan, dtype=np.float64)
    ok = np.isfinite(numer) & np.isfinite(denom) & (denom > 0)
    out[ok] = numer[ok] / denom[ok]
    return out


def _smooth(values: np.ndarray, length: int, alpha: float) -> np.ndarray:
    """Smooth the first contiguous finite run. Leading gaps stay missing."""

    _require_length(length, "length")
    values = np.asarray(values, dtype=np.float64)
    out = np.full(values.shape, np.nan)
    start = 0
    while start < values.size and not np.isfinite(values[start]):
        start += 1
    end = start
    while end < values.size and np.isfinite(values[end]):
        end += 1
    run = values[start:end]
    if run.size < length:
        return out
    previous = float(np.mean(run[:length]))
    out[start + length - 1] = previous
    keep = 1.0 - alpha
    for offset in range(length, run.size):
        previous = alpha * float(run[offset]) + keep * previous
        out[start + offset] = previous
    return out


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full(values.shape, np.nan)
    if values.size < window:
        return out
    cumulative = np.cumsum(values)
    out[window - 1] = cumulative[window - 1] / window
    if values.size > window:
        out[window:] = (cumulative[window:] - cumulative[:-window]) / window
    return out


def _rolling_std(values: np.ndarray, window: int, ddof: int) -> np.ndarray:
    return pd.Series(values).rolling(window, min_periods=window).std(ddof=ddof).to_numpy(dtype=np.float64)


def _rsi_value(avg_gain: float, avg_loss: float) -> float:
    if avg_gain == 0.0 and avg_loss == 0.0:
        return 50.0
    if avg_loss == 0.0:
        return 100.0
    if avg_gain == 0.0:
        return 0.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _require_length(length: int, name: str) -> None:
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise FeatureError(f"{name} must be a positive integer")
