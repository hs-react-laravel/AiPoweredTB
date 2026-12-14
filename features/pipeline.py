"""Shared point-in-time feature pipeline.

``generate`` is the only implementation. Historical research calls it on the
stored series. A live decision calls it with ``as_of_ms`` set to the decision
clock, which keeps candles whose close is already known and then runs the
same function. Every feature reads the current bar and older bars only, so
the last row of a live call is the historical row of that close.

Example. The 15m bar that opens 03:45 is available at 04:00. Generating with
``as_of_ms`` at 04:00 includes it. Generating one millisecond earlier does
not, and no later close can change the 04:00 row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from features.errors import FeatureError
from features.indicators import indicator_features
from features.ribbon import ribbon_features
from features.scaling import rolling_zscore
from features.spec import FeatureParams, definitions, manifest, output_columns, spec_version
from features.structure import structure_features

_REQUIRED = ("open_time_ms", "available_at_ms", "open", "high", "low", "close", "volume")
_IDENTITY = ("open_time_ms", "available_at_ms")


class FeaturePipeline:
    """Turn closed candles into the versioned feature frame."""

    def __init__(self, params: FeatureParams | None = None) -> None:
        self.params = params or FeatureParams()
        self.params.validate()

    @property
    def version(self) -> str:
        return spec_version(self.params)

    def manifest(self) -> dict:
        return manifest(self.params)

    def generate(self, candles: pd.DataFrame, *, as_of_ms: int | None = None) -> pd.DataFrame:
        """Features for every candle closed at ``as_of_ms``, or for the whole frame."""

        prepared = _prepare(candles, as_of_ms)
        columns = output_columns(self.params)
        if prepared.empty:
            return _empty(columns, self.version, self.manifest())

        high = prepared["high"].to_numpy(dtype=np.float64)
        low = prepared["low"].to_numpy(dtype=np.float64)
        close = prepared["close"].to_numpy(dtype=np.float64)
        volume = prepared["volume"].to_numpy(dtype=np.float64)
        params = self.params
        raw, range_ = indicator_features(
            high,
            low,
            close,
            volume,
            ema_length=params.ema_length,
            rsi_length=params.rsi_length,
            macd_fast=params.macd_fast,
            macd_slow=params.macd_slow,
            macd_signal=params.macd_signal,
            atr_length=params.atr_length,
            volume_window=params.volume_window,
            vol_window=params.vol_window,
            momentum_length=params.momentum_length,
        )
        raw.update(ribbon_features(close, range_))
        raw.update(structure_features(high, low, close, range_, left=params.swing_left, right=params.swing_right))

        data: dict[str, np.ndarray] = {
            "open_time_ms": prepared["open_time_ms"].to_numpy(dtype=np.int64),
            "available_at_ms": prepared["available_at_ms"].to_numpy(dtype=np.int64),
        }
        for item in definitions(params):
            if item.name not in raw:
                raise FeatureError(f"feature {item.name} was not computed")
            values = np.asarray(raw[item.name], dtype=np.float64)
            data[item.name] = values
            if item.normalize:
                data[f"{item.name}_z"] = rolling_zscore(values, params.norm_window)
        frame = pd.DataFrame(data, columns=list(columns))
        frame.attrs["feature_spec_version"] = self.version
        frame.attrs["feature_manifest"] = self.manifest()
        return frame

    def latest(self, candles: pd.DataFrame, *, as_of_ms: int) -> pd.Series:
        """The single feature row a decision at ``as_of_ms`` is allowed to see."""

        frame = self.generate(candles, as_of_ms=as_of_ms)
        if frame.empty:
            raise FeatureError(f"no closed candle is available at {as_of_ms}")
        return frame.iloc[-1]


def _prepare(candles: pd.DataFrame, as_of_ms: int | None) -> pd.DataFrame:
    missing = [name for name in _REQUIRED if name not in candles.columns]
    if missing:
        raise FeatureError(f"candles are missing {', '.join(missing)}")
    frame = candles.loc[:, list(_REQUIRED)].copy()
    if as_of_ms is not None:
        ready = pd.to_numeric(frame["available_at_ms"], errors="coerce")
        frame = frame.loc[ready <= int(as_of_ms)]
    if frame.empty:
        return frame.reset_index(drop=True)

    opens = _integer_clock(frame["open_time_ms"], "open_time_ms")
    ready = _integer_clock(frame["available_at_ms"], "available_at_ms")
    frame = frame.assign(open_time_ms=opens, available_at_ms=ready)
    frame = frame.sort_values(["open_time_ms", "available_at_ms"], kind="mergesort").reset_index(drop=True)
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    ready = frame["available_at_ms"].to_numpy(dtype=np.int64)
    if opens.size >= 2 and np.any(np.diff(opens) <= 0):
        raise FeatureError("open_time_ms must be strictly increasing")
    if ready.size >= 2 and np.any(np.diff(ready) <= 0):
        raise FeatureError("available_at_ms must increase with open_time_ms")
    if np.any(ready < opens):
        raise FeatureError("available_at_ms cannot precede open_time_ms")
    _require_prices(frame, opens)
    return frame


def _integer_clock(values: pd.Series, name: str) -> np.ndarray:
    clock = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(clock).all():
        raise FeatureError(f"{name} must be a finite millisecond timestamp")
    rounded = np.rint(clock)
    if np.any(np.abs(clock - rounded) > 1e-6):
        raise FeatureError(f"{name} must be an integer millisecond timestamp")
    return rounded.astype(np.int64)


def _require_prices(frame: pd.DataFrame, opens: np.ndarray) -> None:
    open_ = frame["open"].to_numpy(dtype=np.float64)
    high = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    close = frame["close"].to_numpy(dtype=np.float64)
    volume = frame["volume"].to_numpy(dtype=np.float64)
    body_high = np.maximum(open_, close)
    body_low = np.minimum(open_, close)
    bad = (
        ~np.isfinite(open_)
        | ~np.isfinite(high)
        | ~np.isfinite(low)
        | ~np.isfinite(close)
        | ~np.isfinite(volume)
        | (close <= 0)
        | (open_ <= 0)
        | (volume < 0)
        | (high < low)
        | (high < body_high)
        | (low > body_low)
    )
    if bad.any():
        index = int(np.flatnonzero(bad)[0])
        raise FeatureError(f"candle at open_time_ms {int(opens[index])} is not a valid positive-price bar")


def _empty(columns: tuple[str, ...], version: str, description: dict) -> pd.DataFrame:
    data = {
        name: pd.Series(dtype="int64" if name in _IDENTITY else "float64")
        for name in columns
    }
    frame = pd.DataFrame(data)
    frame.attrs["feature_spec_version"] = version
    frame.attrs["feature_manifest"] = description
    return frame
