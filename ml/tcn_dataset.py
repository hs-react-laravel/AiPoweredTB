"""Rolling sequences of point-in-time features for a causal temporal CNN.

A sample that decides at bar ``t`` contains feature rows

```
[t - length + 1, t]
```

in time order. The row at ``t`` is the last step. Bars after ``t`` are not
in the window. The label at ``t`` is the ATR-scaled direction used by the
Gaussian classifier, and the ATR-scaled return is stored beside it. Neither
is inside the window. A window with a missing feature, or a bar without
every horizon label, is left out of the training sequences.

The scale is fit on feature rows at or before the last training bar. Later
rows use that scale and do not change it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from data.errors import DataError
from features.indicators import atr as wilder_atr
from features.pipeline import FeaturePipeline
from features.spec import FeatureParams
from ml.gaussian_direction import CLASS_INDEX, CLASS_LABELS, FEATURE_COLUMNS, direction_labels

TCN_VERSION = "1.0.0"


class TCNError(DataError):
    """A causal sequence or the temporal CNN cannot be built."""


@dataclass(frozen=True)
class DirectionSeries:
    """Point-in-time features, class labels, and ATR-scaled forward returns.

    ``returns`` is ``(bars, horizons)``. A return at bar ``t`` uses the close
    ``horizon`` bars ahead and the ATR known at ``t``. It is not a feature.
    """

    features: np.ndarray
    labels: np.ndarray
    returns: np.ndarray
    open_time_ms: np.ndarray


@dataclass(frozen=True)
class SequenceBuild:
    """Aligned feature matrix, horizon labels, and the bars that can open a window."""

    features: np.ndarray
    labels: np.ndarray
    open_time_ms: np.ndarray
    ends: np.ndarray
    returns: np.ndarray


@dataclass(frozen=True)
class FeatureScale:
    """Training-row mean and scale applied to every later window."""

    center: np.ndarray
    scale: np.ndarray

    def apply(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.center.shape[0]:
            raise TCNError("features must have one column per fitted input")
        return (values - self.center) / self.scale

    def to_dict(self) -> dict:
        return {"center": self.center.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, payload: dict) -> FeatureScale:
        scale = cls(
            center=np.asarray(payload["center"], dtype=np.float64),
            scale=np.asarray(payload["scale"], dtype=np.float64),
        )
        if scale.center.ndim != 1 or scale.scale.shape != scale.center.shape:
            raise TCNError("feature scale must have one value per column")
        if not np.isfinite(scale.center).all() or not np.isfinite(scale.scale).all() or np.any(scale.scale <= 0):
            raise TCNError("feature scale must be finite and positive")
        return scale


class ReturnDataset(Dataset):
    """Windows shaped ``(channels, length)`` and one ATR-scaled return per horizon."""

    def __init__(self, windows: np.ndarray, returns: np.ndarray) -> None:
        features = np.asarray(windows, dtype=np.float32)
        targets = np.asarray(returns, dtype=np.float32)
        if features.ndim != 3 or targets.ndim != 2 or features.shape[0] != targets.shape[0]:
            raise TCNError("each sequence needs one return per horizon")
        if features.shape[0] == 0:
            raise TCNError("a sequence dataset needs at least one window")
        if not np.isfinite(targets).all():
            raise TCNError("return targets must be finite")
        self.windows = torch.from_numpy(np.ascontiguousarray(features))
        self.returns = torch.from_numpy(np.ascontiguousarray(targets))

    def __len__(self) -> int:
        return int(self.windows.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.windows[index], self.returns[index]


class TCNDataset(Dataset):
    """Windows shaped ``(channels, length)`` and one class index per horizon."""

    def __init__(self, windows: np.ndarray, labels: np.ndarray) -> None:
        features = np.asarray(windows, dtype=np.float32)
        targets = np.asarray(labels, dtype=np.int64)
        if features.ndim != 3 or targets.ndim != 2 or features.shape[0] != targets.shape[0]:
            raise TCNError("each sequence needs one class index per horizon")
        if features.shape[0] == 0:
            raise TCNError("a sequence dataset needs at least one window")
        self.windows = torch.from_numpy(np.ascontiguousarray(features))
        self.labels = torch.from_numpy(np.ascontiguousarray(targets))

    def __len__(self) -> int:
        return int(self.windows.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.windows[index], self.labels[index]


def prepare_direction_series(
    candles: pd.DataFrame,
    feature_params: FeatureParams,
    horizons: tuple[int, ...],
    band: float,
) -> DirectionSeries:
    """Features and forward labels, before a sequence length is chosen."""

    _ordered, frame, features = point_in_time_matrix(candles, feature_params)
    close = _ordered["close"].to_numpy(dtype=np.float64)
    atr = wilder_atr(
        _ordered["high"].to_numpy(dtype=np.float64),
        _ordered["low"].to_numpy(dtype=np.float64),
        close,
        feature_params.atr_length,
    )
    label_frame = direction_labels(close, atr, horizons, band)
    labels = np.column_stack(
        [label_frame[f"label_{horizon}"].to_numpy(dtype=np.float64) for horizon in horizons]
    )
    returns = np.column_stack(
        [label_frame[f"return_{horizon}"].to_numpy(dtype=np.float64) for horizon in horizons]
    )
    if labels.shape[0] != features.shape[0] or returns.shape != labels.shape:
        raise TCNError("direction labels do not match the feature rows")
    return DirectionSeries(
        features=features,
        labels=labels,
        returns=returns,
        open_time_ms=frame["open_time_ms"].to_numpy(dtype=np.int64),
    )


def supervised_sequences(
    candles: pd.DataFrame,
    feature_params: FeatureParams,
    horizons: tuple[int, ...],
    band: float,
    length: int,
) -> SequenceBuild:
    """Point-in-time features, ATR direction labels, and window end bars."""

    series = prepare_direction_series(candles, feature_params, horizons, band)
    return SequenceBuild(
        features=series.features,
        labels=series.labels,
        open_time_ms=series.open_time_ms,
        ends=sequence_ends(series.features, series.labels, length),
        returns=series.returns,
    )


def point_in_time_matrix(
    candles: pd.DataFrame,
    feature_params: FeatureParams,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Sorted candles, the feature frame, and the model columns in that row order."""

    feature_params.validate()
    ordered = _ordered_candles(candles)
    frame = FeaturePipeline(feature_params).generate(ordered)
    if len(frame) != len(ordered):
        raise TCNError("feature rows do not match the candle rows")
    missing = [name for name in FEATURE_COLUMNS if name not in frame.columns]
    if missing:
        raise TCNError(f"feature frame is missing {', '.join(missing)}")
    matrix = frame.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    return ordered, frame, matrix


def finite_windows(features: np.ndarray, length: int) -> np.ndarray:
    """Bar indices whose ``length`` rows ending at that bar are all finite."""

    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2:
        raise TCNError("features must be a bar by column matrix")
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise TCNError("sequence length must be a positive integer")
    rows = values.shape[0]
    if rows < length:
        return np.empty(0, dtype=np.int64)
    finite = np.isfinite(values).all(axis=1).astype(np.int64)
    cumulative = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(finite)))
    ends = np.arange(length - 1, rows, dtype=np.int64)
    starts = ends - length + 1
    complete = (cumulative[ends + 1] - cumulative[starts]) == length
    return ends[complete]


def sequence_ends(features: np.ndarray, labels: np.ndarray, length: int) -> np.ndarray:
    """Window ends with a finite feature history and a finite label on every horizon."""

    targets = np.asarray(labels, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[0] != np.asarray(features).shape[0]:
        raise TCNError("each bar needs one label row")
    ends = finite_windows(features, length)
    if ends.size == 0:
        return ends
    known = np.isfinite(targets[ends]).all(axis=1)
    return ends[known]


def split_ends(
    ends: np.ndarray,
    embargo: int,
    train_fraction: float,
    validation_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Chronological ends. A label that reaches the next block is purged.

    ``embargo`` is the longest forward horizon. The sequence itself looks
    backward, so the purge is the label reach and not the window length.
    """

    values = np.asarray(ends, dtype=np.int64)
    if values.ndim != 1:
        raise TCNError("sequence ends must be one chronological series")
    if values.size and np.any(np.diff(values) <= 0):
        raise TCNError("sequence ends must be strictly increasing")
    if isinstance(embargo, bool) or not isinstance(embargo, int) or embargo < 1:
        raise TCNError("embargo must be a positive integer number of bars")
    count = int(values.size)
    train_end = int(count * train_fraction)
    validation_end = int(count * (train_fraction + validation_fraction))
    if count < 3 or not (0 < train_end < validation_end < count):
        raise TCNError("the labeled sample is too small for a train, validation, and test split")
    train = values[:train_end]
    validation = values[train_end:validation_end]
    test = values[validation_end:]
    validation_bar = int(validation[0])
    test_bar = int(test[0])
    train_keep = train + embargo < validation_bar
    validation_keep = validation + embargo < test_bar
    purged_train = int(np.count_nonzero(~train_keep))
    purged_validation = int(np.count_nonzero(~validation_keep))
    train = train[train_keep]
    validation = validation[validation_keep]
    if train.size == 0 or validation.size == 0 or test.size == 0:
        raise TCNError("purging the label overlap removed a split; use a longer series or a shorter horizon")
    return train, validation, test, purged_train, purged_validation


def fit_scale(features: np.ndarray, last_row: int) -> FeatureScale:
    """Mean and scale of finite rows at indices ``0`` through ``last_row``."""

    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2:
        raise TCNError("features must be a bar by column matrix")
    if isinstance(last_row, bool) or not isinstance(last_row, int) or not 0 <= last_row < values.shape[0]:
        raise TCNError("the training cut must be a row inside the feature matrix")
    block = values[: last_row + 1]
    finite = block[np.isfinite(block).all(axis=1)]
    if finite.shape[0] < 2:
        raise TCNError("the training cut needs at least two finite feature rows to scale")
    center = finite.mean(axis=0)
    scale = finite.std(axis=0, ddof=1)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    return FeatureScale(center=center, scale=scale)


def gather_windows(features: np.ndarray, ends: np.ndarray, length: int) -> np.ndarray:
    """``(batch, channels, length)`` windows. Time increases toward the decision bar.

    The value at time offset ``length - 1`` is the feature row ``ends[i]``.
    The oldest row in the window is ``ends[i] - length + 1``.
    """

    values = np.asarray(features, dtype=np.float64)
    stops = np.asarray(ends, dtype=np.int64)
    if values.ndim != 2 or stops.ndim != 1:
        raise TCNError("windows need a feature matrix and one end index per sequence")
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise TCNError("sequence length must be a positive integer")
    if stops.size == 0:
        return np.empty((0, values.shape[1], length), dtype=np.float32)
    if np.any(stops < length - 1) or np.any(stops >= values.shape[0]):
        raise TCNError("a sequence end is outside the series")
    offsets = np.arange(length, dtype=np.int64)
    rows = stops[:, None] - length + 1 + offsets[None, :]
    gathered = values[rows]
    if not np.isfinite(gathered).all():
        raise TCNError("a sequence window contains a missing feature")
    return np.ascontiguousarray(gathered.transpose(0, 2, 1), dtype=np.float32)


def encode_labels(labels: np.ndarray) -> np.ndarray:
    """Map direction labels ``-1, 0, 1`` to class indices ``0, 1, 2``."""

    values = np.asarray(labels, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise TCNError("class labels must be a finite horizon matrix")
    encoded = np.full(values.shape, -1, dtype=np.int64)
    for label, index in CLASS_INDEX.items():
        encoded[values == label] = index
    if np.any(encoded < 0):
        raise TCNError("class labels must be down (-1), sideways (0), or up (1)")
    return encoded


def class_weights(encoded: np.ndarray, horizons: tuple[int, ...]) -> np.ndarray:
    """Inverse-frequency weight per horizon, with mean 1 inside that horizon."""

    labels = np.asarray(encoded, dtype=np.int64)
    if labels.ndim != 2 or labels.shape[1] != len(horizons):
        raise TCNError("class weights need one column per horizon")
    weights = np.empty((len(horizons), len(CLASS_LABELS)), dtype=np.float64)
    for horizon_index, horizon in enumerate(horizons):
        counts = np.bincount(labels[:, horizon_index], minlength=len(CLASS_LABELS)).astype(np.float64)
        if np.any(counts < 1):
            found = ", ".join(
                f"{name}={int(counts[index])}" for index, name in enumerate(("down", "sideways", "up"))
            )
            raise TCNError(f"horizon {horizon} training block is missing a class ({found})")
        weights[horizon_index] = counts.sum() / (len(CLASS_LABELS) * counts)
    return weights


def _ordered_candles(candles: pd.DataFrame) -> pd.DataFrame:
    required = ("open_time_ms", "available_at_ms", "open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in candles.columns]
    if missing:
        raise TCNError(f"candles are missing {', '.join(missing)}")
    frame = candles.loc[:, list(required)].copy()
    return frame.sort_values(["open_time_ms", "available_at_ms"], kind="mergesort").reset_index(drop=True)
