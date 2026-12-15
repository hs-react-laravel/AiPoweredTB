"""Multi-horizon trend scan and a gradient-boosted trend model.

The label looks forward. At bar ``t`` the scanner scores each horizon ``h``
with the volatility-scaled log return

```
z_h(t) = log(close[t + h] / close[t]) / (realized_vol[t] * sqrt(h))
```

``realized_vol[t]`` is the trailing sample standard deviation of log returns
already stored on the feature row, so the scale is known at ``t``. The scan
keeps the horizon with the largest absolute score and breaks ties toward the
shortest horizon. That score is the label's strength. The trend is bullish
when the score is at least ``z_min``, bearish when it is at most ``-z_min``,
and neutral inside the band. Bars that do not have every horizon, or whose
volatility is missing, stay unlabeled.

Features are the point-in-time ribbon, fractal swings, and the intermediate
market-structure book: side, persistence, strength, break of structure,
change of character, and retracement. Those structure columns are known at
the bar close. A tree model never sees ``z_h`` or the chosen horizon.
Training uses chronological fit, early-stopping validation, calibration,
and test blocks. Forward-label overlap is purged at each boundary. The
test block is scored once, including calibration, macro F1, and the
class-frequency and trend-persistence baselines.

The classifier predicts bearish, neutral, or bullish. Its probabilities are
temperature-scaled on the calibration block. Trend strength is the signed
gap between the bullish and bearish probabilities after that scaling.
EMA and ribbon rules are scored on the same test labels. The EMA rule reads
``ema_dist`` with a dead zone of ``ema_tau`` ATR. The ribbon rules read
``dstack``: one fires at ``ribbon_depth``, and one fires only on a full stack.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from data.availability import format_utc
from data.errors import DataError
from feature_store import FeatureStore
from features.indicators import atr as wilder_atr
from features.pipeline import FeaturePipeline
from features.ribbon import RIBBON_LENGTHS
from features.spec import FeatureParams, spec_version
from structure.directional_change import DirectionalChange
from structure.multi_scale import ATR_LENGTH
from structure.structure_state import read_structure

SCANNER_VERSION = "1.1.0"
FULL_STACK = len(RIBBON_LENGTHS)

CLASS_LABELS = (-1, 0, 1)
CLASS_NAMES = ("bearish", "neutral", "bullish")
CLASS_INDEX = {-1: 0, 0: 1, 1: 2}

# Ribbon state, swing structure, momentum, volatility, and volume.
# Leap stays in stack-depth units. Its rolling z-score is missing on quiet
# stretches where the window does not move, which would drop those bars.
PIPELINE_FEATURE_COLUMNS = (
    "dstack",
    "tstack",
    "phase",
    "phase_stack",
    "spread_z",
    "leap_d",
    "leap_t",
    "swing_high",
    "swing_low",
    "hh",
    "hl",
    "lh",
    "ll",
    "bos_up",
    "bos_down",
    "support_dist_z",
    "resistance_dist_z",
    "ema_dist_z",
    "rsi_z",
    "macd_hist_z",
    "momentum_z",
    "atr_pct_z",
    "realized_vol_z",
    "volume_ratio_z",
)

# Intermediate structure, confirmed at the bar close. Not a pipeline column.
STRUCTURE_COLUMNS = (
    "structure_side",
    "structure_persistence",
    "structure_strength",
    "structure_bos",
    "structure_choch",
    "structure_retracement",
)
FEATURE_COLUMNS = PIPELINE_FEATURE_COLUMNS + STRUCTURE_COLUMNS

LABEL_FORMULA = (
    "z_h(t) = log(close[t+h] / close[t]) / (realized_vol[t] * sqrt(h)); "
    "h* = argmax |z_h| with the shortest horizon winning a tie; "
    "strength = z_h*; bullish if strength >= z_min, bearish if strength <= -z_min, else neutral"
)


class TrendScanError(DataError):
    """Trend labels or the scanner model cannot be built."""


@dataclass(frozen=True)
class TrendScanParams:
    """Label horizons, the neutral band, the purge split, and the trees."""

    horizons: tuple[int, ...] = (8, 16, 32, 64)
    z_min: float = 1.0
    ema_tau: float = 0.5
    ribbon_depth: int = 8
    train_fraction: float = 0.70
    calibration_fraction: float = 0.15
    n_estimators: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 80
    early_stopping_rounds: int = 40
    validation_fraction: float = 0.15  # Fraction of the original training block.
    seed: int = 7

    def validate(self) -> None:
        if not self.horizons:
            raise TrendScanError("horizons must include at least one lookforward")
        cleaned = []
        for horizon in self.horizons:
            if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
                raise TrendScanError("each horizon must be a positive integer number of bars")
            cleaned.append(horizon)
        if len(set(cleaned)) != len(cleaned):
            raise TrendScanError("horizons must be unique")
        if tuple(sorted(cleaned)) != self.horizons:
            raise TrendScanError("horizons must be listed shortest first so a tie keeps the short one")
        if not np.isfinite(self.z_min) or self.z_min <= 0:
            raise TrendScanError("z_min must be a positive finite band")
        if not np.isfinite(self.ema_tau) or self.ema_tau < 0:
            raise TrendScanError("ema_tau must be zero or a positive ATR distance")
        if isinstance(self.ribbon_depth, bool) or not isinstance(self.ribbon_depth, int):
            raise TrendScanError("ribbon_depth must be an integer stack depth")
        if not 1 <= self.ribbon_depth <= FULL_STACK:
            raise TrendScanError(f"ribbon_depth must be from 1 through {FULL_STACK}")
        if not np.isfinite(self.validation_fraction) or not 0 < self.validation_fraction < 0.5:
            raise TrendScanError("validation_fraction must be between 0 and 0.5")
        fractions = (self.train_fraction, self.calibration_fraction)
        if any(not np.isfinite(value) or value <= 0 for value in fractions):
            raise TrendScanError("train and calibration fractions must be positive")
        if self.train_fraction + self.calibration_fraction >= 1:
            raise TrendScanError("train and calibration fractions must leave a test block")
        integers = {
            "n_estimators": self.n_estimators,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "early_stopping_rounds": self.early_stopping_rounds,
            "seed": self.seed,
        }
        for name, value in integers.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise TrendScanError(f"{name} must be a positive integer")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise TrendScanError("learning_rate must be positive")

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["horizons"] = list(self.horizons)
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> TrendScanParams:
        data = dict(payload)
        data["horizons"] = tuple(int(horizon) for horizon in data["horizons"])
        params = cls(**data)
        params.validate()
        return params


@dataclass(frozen=True)
class SampleSplit:
    """Purged train, calibration, and test rows from one labeled frame."""

    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    purged_train: int
    purged_calibration: int
    fit: pd.DataFrame | None = None
    validation: pd.DataFrame | None = None
    purged_fit: int = 0


def trend_labels(
    close: np.ndarray,
    realized_vol: np.ndarray,
    horizons: tuple[int, ...],
    z_min: float,
) -> pd.DataFrame:
    """Forward trend label, strength, and chosen horizon, one row per close.

    ``realized_vol`` aligns with ``close`` and is treated as known at that
    bar. The forward close is the only future input.
    """

    close = np.asarray(close, dtype=np.float64)
    realized_vol = np.asarray(realized_vol, dtype=np.float64)
    if close.shape != realized_vol.shape:
        raise TrendScanError("realized_vol must have one value per close")
    horizons = _ordered_horizons(horizons)
    if not np.isfinite(z_min) or z_min <= 0:
        raise TrendScanError("z_min must be a positive finite band")

    log_close = np.full(close.shape, np.nan)
    positive = np.isfinite(close) & (close > 0)
    log_close[positive] = np.log(close[positive])
    scores = np.column_stack([_scaled_forward(log_close, realized_vol, horizon) for horizon in horizons])
    magnitude = np.abs(scores)
    known = np.isfinite(magnitude).all(axis=1)
    picked = np.argmax(np.where(known[:, None], magnitude, -np.inf), axis=1)
    strength = np.full(close.size, np.nan)
    horizon = np.full(close.size, np.nan)
    label = np.full(close.size, np.nan)
    rows = np.flatnonzero(known)
    if rows.size:
        chosen = picked[rows]
        values = scores[rows, chosen]
        strength[rows] = values
        horizon[rows] = np.asarray(horizons, dtype=np.float64)[chosen]
        label[rows] = np.where(values >= z_min, 1.0, np.where(values <= -z_min, -1.0, 0.0))
    return pd.DataFrame({"label": label, "strength": strength, "horizon": horizon})


def persistence_labels(
    close: np.ndarray,
    realized_vol: np.ndarray,
    horizons: tuple[int, ...],
    z_min: float,
) -> pd.DataFrame:
    """Trend class of the strongest completed backward move.

    The formula matches the forward scan, with the window ending at the bar.
    A later close does not change it.
    """

    close = np.asarray(close, dtype=np.float64)
    realized_vol = np.asarray(realized_vol, dtype=np.float64)
    if close.shape != realized_vol.shape:
        raise TrendScanError("realized_vol must have one value per close")
    horizons = _ordered_horizons(horizons)
    if not np.isfinite(z_min) or z_min <= 0:
        raise TrendScanError("z_min must be a positive finite band")
    log_close = np.full(close.shape, np.nan)
    positive = np.isfinite(close) & (close > 0)
    log_close[positive] = np.log(close[positive])
    scores = np.column_stack([_scaled_backward(log_close, realized_vol, horizon) for horizon in horizons])
    magnitude = np.abs(scores)
    known = np.isfinite(magnitude).all(axis=1)
    picked = np.argmax(np.where(known[:, None], magnitude, -np.inf), axis=1)
    strength = np.full(close.size, np.nan)
    horizon = np.full(close.size, np.nan)
    label = np.full(close.size, np.nan)
    rows = np.flatnonzero(known)
    if rows.size:
        chosen = picked[rows]
        values = scores[rows, chosen]
        strength[rows] = values
        horizon[rows] = np.asarray(horizons, dtype=np.float64)[chosen]
        label[rows] = np.where(values >= z_min, 1.0, np.where(values <= -z_min, -1.0, 0.0))
    return pd.DataFrame({"label": label, "strength": strength, "horizon": horizon})


def class_frequency_baseline(train_labels: np.ndarray, rows: int) -> np.ndarray:
    """Repeat the most common training class. Ties keep the earlier class label."""

    labels = np.asarray(train_labels, dtype=np.int64)
    if labels.size == 0 or rows < 1:
        raise TrendScanError("class frequency needs training labels and test rows")
    counts = np.bincount(np.array([CLASS_INDEX[int(value)] for value in labels], dtype=np.int64), minlength=3)
    mode = int(CLASS_LABELS[int(np.argmax(counts))])
    return np.full(rows, mode, dtype=np.int64)


def ema_trend(ema_dist: np.ndarray, tau: float) -> np.ndarray:
    """Bullish above ``+tau`` ATR, bearish below ``-tau`` ATR, otherwise neutral."""

    values = np.asarray(ema_dist, dtype=np.float64)
    out = np.full(values.shape, np.nan)
    known = np.isfinite(values)
    out[known] = 0.0
    out[known & (values > tau)] = 1.0
    out[known & (values < -tau)] = -1.0
    return out


def ribbon_trend(dstack: np.ndarray, depth: int) -> np.ndarray:
    """Bullish at ``+depth`` or more, bearish at ``-depth`` or less, otherwise neutral."""

    values = np.asarray(dstack, dtype=np.float64)
    out = np.full(values.shape, np.nan)
    known = np.isfinite(values)
    out[known] = 0.0
    out[known & (values >= depth)] = 1.0
    out[known & (values <= -depth)] = -1.0
    return out


def assemble_frame(
    candles: pd.DataFrame,
    feature_params: FeatureParams | None = None,
    scan_params: TrendScanParams | None = None,
) -> pd.DataFrame:
    """Point-in-time features plus the forward label, in time order."""

    feature_params = feature_params or FeatureParams()
    scan_params = scan_params or TrendScanParams()
    feature_params.validate()
    scan_params.validate()
    ordered = _ordered_candles(candles)
    features = FeaturePipeline(feature_params).generate(ordered)
    labels = trend_labels(
        ordered["close"].to_numpy(dtype=np.float64),
        features["realized_vol"].to_numpy(dtype=np.float64),
        scan_params.horizons,
        scan_params.z_min,
    )
    structure = market_structure_features(ordered)
    persisted = persistence_labels(
        ordered["close"].to_numpy(dtype=np.float64),
        features["realized_vol"].to_numpy(dtype=np.float64),
        scan_params.horizons,
        scan_params.z_min,
    )
    frame = features.copy()
    for name in STRUCTURE_COLUMNS:
        frame[name] = structure[name].to_numpy(dtype=np.float64)
    frame["bar_index"] = np.arange(len(frame), dtype=np.int64)
    frame["label"] = labels["label"].to_numpy(dtype=np.float64)
    frame["strength_target"] = labels["strength"].to_numpy(dtype=np.float64)
    frame["horizon"] = labels["horizon"].to_numpy(dtype=np.float64)
    frame["persistence_label"] = persisted["label"].to_numpy(dtype=np.float64)
    frame["ema_rule"] = ema_trend(frame["ema_dist"].to_numpy(dtype=np.float64), scan_params.ema_tau)
    frame["ribbon_depth_rule"] = ribbon_trend(frame["dstack"].to_numpy(dtype=np.float64), scan_params.ribbon_depth)
    frame["ribbon_full_rule"] = ribbon_trend(frame["dstack"].to_numpy(dtype=np.float64), FULL_STACK)
    return frame


def split_samples(frame: pd.DataFrame, params: TrendScanParams) -> SampleSplit:
    """Time-ordered split with the forward-label overlap purged out of earlier blocks."""

    params.validate()
    eligible = _eligible(frame)
    count = len(eligible)
    train_end = int(count * params.train_fraction)
    calibration_end = int(count * (params.train_fraction + params.calibration_fraction))
    if count < 3 or not (0 < train_end < calibration_end < count):
        raise TrendScanError("the labeled sample is too small for a train, calibration, and test split")
    train = eligible.iloc[:train_end]
    calibration = eligible.iloc[train_end:calibration_end]
    test = eligible.iloc[calibration_end:]
    embargo = max(params.horizons)
    calibration_bar = int(calibration["bar_index"].iloc[0])
    test_bar = int(test["bar_index"].iloc[0])
    train_keep = train["bar_index"].to_numpy(dtype=np.int64) + embargo < calibration_bar
    calibration_keep = calibration["bar_index"].to_numpy(dtype=np.int64) + embargo < test_bar
    purged_train = int(np.count_nonzero(~train_keep))
    purged_calibration = int(np.count_nonzero(~calibration_keep))
    train = train.iloc[np.flatnonzero(train_keep)]
    calibration = calibration.iloc[np.flatnonzero(calibration_keep)]
    if train.empty or calibration.empty or test.empty:
        raise TrendScanError("purging the label overlap removed a split; use a longer series or shorter horizons")
    # Early stopping must not see the calibration block. Use a later slice of
    # the training period for early stopping and purge the forward-label overlap.
    validation_start = int(len(train) * (1.0 - params.validation_fraction))
    if not 0 < validation_start < len(train):
        raise TrendScanError("not enough training rows for early-stopping validation")
    fit = train.iloc[:validation_start]
    validation = train.iloc[validation_start:]
    validation_bar = int(validation["bar_index"].iloc[0])
    fit_keep = fit["bar_index"].to_numpy(dtype=np.int64) + embargo < validation_bar
    purged_fit = int(np.count_nonzero(~fit_keep))
    fit = fit.iloc[np.flatnonzero(fit_keep)]
    if fit.empty or validation.empty:
        raise TrendScanError("early-stopping split is empty after purging")
    return SampleSplit(train, calibration, test, purged_train, purged_calibration,
                       fit, validation, purged_fit)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None = None,
) -> dict:
    """Accuracy, class scores, and directional hit rate for labels in {-1, 0, 1}."""

    actual = np.asarray(y_true, dtype=np.int64)
    predicted = np.asarray(y_pred, dtype=np.int64)
    if actual.shape != predicted.shape:
        raise TrendScanError("predictions and labels must have the same length")
    matrix = np.zeros((3, 3), dtype=np.int64)
    actual_index = np.array([CLASS_INDEX[int(value)] for value in actual], dtype=np.int64)
    predicted_index = np.array([CLASS_INDEX[int(value)] for value in predicted], dtype=np.int64)
    np.add.at(matrix, (actual_index, predicted_index), 1)
    total = int(matrix.sum())
    per_class = {}
    recalls = []
    f1_scores = []
    for index, name in enumerate(CLASS_NAMES):
        support = int(matrix[index].sum())
        called = int(matrix[:, index].sum())
        hits = int(matrix[index, index])
        recall = hits / support if support else None
        precision = hits / called if called else (0.0 if support else None)
        if precision is None or recall is None:
            f1 = None
        elif precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2.0 * precision * recall / (precision + recall)
        if recall is not None:
            recalls.append(recall)
        if f1 is not None:
            f1_scores.append(f1)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    active_prediction = predicted != 0
    active_label = actual != 0
    directional_precision = (
        float(np.mean(predicted[active_prediction] == actual[active_prediction])) if active_prediction.any() else None
    )
    directional_recall = float(np.mean(predicted[active_label] == actual[active_label])) if active_label.any() else None
    result = {
        "rows": total,
        "accuracy": float(np.trace(matrix) / total) if total else None,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else None,
        "directional_precision": directional_precision,
        "directional_recall": directional_recall,
        "per_class": per_class,
        "confusion": matrix.tolist(),
    }
    if proba is not None:
        probabilities = np.asarray(proba, dtype=np.float64)
        result["log_loss"] = _log_loss(probabilities, actual_index)
        result["brier"] = _brier(probabilities, actual_index)
    # A wrong-way directional prediction is worse than an abstention.
    if active_prediction.any():
        result["opposite_direction_rate"] = float(np.mean(
            predicted[active_prediction] == -actual[active_prediction]
        ))
        result["directional_coverage"] = float(np.mean(active_prediction))
    else:
        result["opposite_direction_rate"] = None
        result["directional_coverage"] = 0.0
    return result


def expected_calibration_error(proba: np.ndarray, y_index: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    """Confidence ECE and the reliability table. ``y_index`` is 0, 1, or 2."""

    probabilities = np.asarray(proba, dtype=np.float64)
    actual = np.asarray(y_index, dtype=np.int64)
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = predicted == actual
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    error = 0.0
    count = len(actual)
    for index in range(bins):
        if index == bins - 1:
            mask = (confidence >= edges[index]) & (confidence <= edges[index + 1])
        else:
            mask = (confidence >= edges[index]) & (confidence < edges[index + 1])
        size = int(mask.sum())
        if size == 0:
            accuracy = None
            mean_confidence = None
        else:
            accuracy = float(correct[mask].mean())
            mean_confidence = float(confidence[mask].mean())
            error += (size / count) * abs(accuracy - mean_confidence)
        rows.append(
            {
                "bin_low": float(edges[index]),
                "bin_high": float(edges[index + 1]),
                "rows": size,
                "accuracy": accuracy,
                "confidence": mean_confidence,
            }
        )
    return float(error), rows


def fit_temperature(proba: np.ndarray, y_index: np.ndarray) -> float:
    """Scalar temperature that minimizes calibration-block log loss. ``1`` is kept when it wins."""

    logits = np.log(np.clip(np.asarray(proba, dtype=np.float64), 1e-15, 1.0))
    actual = np.asarray(y_index, dtype=np.int64)

    def loss(temperature: float) -> float:
        return _nll(logits, actual, temperature)

    grid = np.exp(np.linspace(np.log(0.05), np.log(10.0), 80))
    best = float(grid[int(np.argmin([loss(float(temperature)) for temperature in grid]))])
    local = np.linspace(best * 0.85, best * 1.15, 41)
    local = local[(local >= 0.05) & (local <= 10.0)]
    best = float(local[int(np.argmin([loss(float(temperature)) for temperature in local]))])
    if loss(1.0) <= loss(best) + 1e-12:
        return 1.0
    return best


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Soften or sharpen class probabilities. ``temperature`` above 1 softens them."""

    if not np.isfinite(temperature) or temperature <= 0:
        raise TrendScanError("temperature must be a positive finite number")
    logits = np.log(np.clip(np.asarray(proba, dtype=np.float64), 1e-15, 1.0))
    return _softmax(logits / float(temperature))


class TrendScanner:
    """Trained classifier, horizon model, and strength for one feature spec."""

    version = SCANNER_VERSION

    def __init__(
        self,
        feature_params: FeatureParams,
        scan_params: TrendScanParams,
        classifier: lgb.Booster,
        *,
        temperature: float,
        classifier_iteration: int,
        horizon_model: lgb.Booster,
        horizon_iteration: int,
    ) -> None:
        self.feature_params = feature_params
        self.scan_params = scan_params
        self.classifier = classifier
        self.temperature = float(temperature)
        self.classifier_iteration = int(classifier_iteration)
        self.horizon_model = horizon_model
        self.horizon_iteration = int(horizon_iteration)
        self.report: dict | None = None

    def predict(self, candles: pd.DataFrame) -> pd.DataFrame:
        """One row per candle, in time order. Unready bars stay missing.

        ``trend`` is -1, 0, or 1. ``strength`` is ``P(bullish) - P(bearish)``
        after temperature scaling, so a bullish lean is positive and a
        bearish lean is negative. ``horizon`` is the predicted scan horizon.
        ``persistence`` is the probability of the trend already completed
        on the backward scan.
        """

        ordered = _ordered_candles(candles)
        features = FeaturePipeline(self.feature_params).generate(ordered)
        structure = market_structure_features(ordered)
        for name in STRUCTURE_COLUMNS:
            features[name] = structure[name].to_numpy(dtype=np.float64)
        matrix = _matrix(features)
        ready = np.isfinite(matrix).all(axis=1)
        probabilities = np.full((len(features), 3), np.nan)
        horizon = np.full(len(features), np.nan)
        if ready.any():
            raw = self.classifier.predict(matrix[ready], num_iteration=self.classifier_iteration)
            probabilities[ready] = apply_temperature(np.asarray(raw, dtype=np.float64), self.temperature)
            horizon_proba = np.asarray(
                self.horizon_model.predict(matrix[ready], num_iteration=self.horizon_iteration),
                dtype=np.float64,
            )
            horizon[ready] = np.asarray(self.scan_params.horizons, dtype=np.float64)[np.argmax(horizon_proba, axis=1)]
        trend = np.full(len(features), np.nan)
        names = np.array([""] * len(features), dtype=object)
        if ready.any():
            chosen = np.argmax(probabilities[ready], axis=1)
            trend[ready] = np.asarray(CLASS_LABELS, dtype=np.float64)[chosen]
            names[ready] = np.asarray(CLASS_NAMES, dtype=object)[chosen]
        strength = probabilities[:, 2] - probabilities[:, 0]
        continued = persistence_labels(
            ordered["close"].to_numpy(dtype=np.float64),
            features["realized_vol"].to_numpy(dtype=np.float64),
            self.scan_params.horizons,
            self.scan_params.z_min,
        )
        persistence = _class_probability(probabilities, continued["label"].to_numpy(dtype=np.float64))
        return pd.DataFrame(
            {
                "open_time_ms": features["open_time_ms"].to_numpy(dtype=np.int64),
                "available_at_ms": features["available_at_ms"].to_numpy(dtype=np.int64),
                "trend": trend,
                "trend_name": names,
                "strength": strength,
                "horizon": horizon,
                "persistence": persistence,
                "p_bearish": probabilities[:, 0],
                "p_neutral": probabilities[:, 1],
                "p_bullish": probabilities[:, 2],
            }
        )

    def save(self, directory: str | Path) -> Path:
        """Write the boosters, the scanner contract, and the calibration report when one is attached."""

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.classifier.save_model(str(path / "classifier.txt"), num_iteration=self.classifier_iteration)
        self.horizon_model.save_model(str(path / "horizon.txt"), num_iteration=self.horizon_iteration)
        payload = {
            "scanner_version": SCANNER_VERSION,
            "feature_spec_version": spec_version(self.feature_params),
            "feature_params": asdict(self.feature_params),
            "scan_params": self.scan_params.to_dict(),
            "feature_columns": list(FEATURE_COLUMNS),
            "structure_columns": list(STRUCTURE_COLUMNS),
            "label_formula": LABEL_FORMULA,
            "class_order": list(CLASS_NAMES),
            "temperature": self.temperature,
            "classifier_best_iteration": self.classifier_iteration,
            "horizon_best_iteration": self.horizon_iteration,
            "strength": "P(bullish) - P(bearish) after temperature scaling",
            "persistence": "probability of the backward-scan class",
        }
        (path / "scanner.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if self.report is not None:
            (path / "calibration_report.json").write_text(
                json.dumps(self.report, indent=2) + "\n",
                encoding="utf-8",
            )
            (path / "calibration_report.md").write_text(render_report(self.report), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path) -> TrendScanner:
        path = Path(directory)
        payload = json.loads((path / "scanner.json").read_text(encoding="utf-8"))
        if payload.get("scanner_version") != SCANNER_VERSION:
            raise TrendScanError(f"scanner version {payload.get('scanner_version')} is not {SCANNER_VERSION}")
        if list(payload.get("feature_columns", [])) != list(FEATURE_COLUMNS):
            raise TrendScanError("saved feature columns do not match this scanner")
        feature_params = FeatureParams(**payload["feature_params"])
        feature_params.validate()
        if spec_version(feature_params) != payload["feature_spec_version"]:
            raise TrendScanError("saved feature spec does not match these parameters")
        scan_params = TrendScanParams.from_dict(payload["scan_params"])
        scanner = cls(
            feature_params,
            scan_params,
            lgb.Booster(model_file=str(path / "classifier.txt")),
            temperature=float(payload["temperature"]),
            classifier_iteration=int(payload["classifier_best_iteration"]),
            horizon_model=lgb.Booster(model_file=str(path / "horizon.txt")),
            horizon_iteration=int(payload["horizon_best_iteration"]),
        )
        report_path = path / "calibration_report.json"
        if report_path.is_file():
            scanner.report = json.loads(report_path.read_text(encoding="utf-8"))
        return scanner


def train_trend_scanner(
    candles: pd.DataFrame,
    feature_params: FeatureParams | None = None,
    scan_params: TrendScanParams | None = None,
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
) -> TrendScanner:
    """Fit on a purged prefix, calibrate, and score the untouched tail once."""

    feature_params = feature_params or FeatureParams()
    scan_params = scan_params or TrendScanParams()
    feature_params.validate()
    scan_params.validate()
    frame = assemble_frame(candles, feature_params, scan_params)
    parts = split_samples(frame, scan_params)
    _require_classes(parts.train["label"], "train")
    _require_classes(parts.calibration["label"], "calibration")
    _require_classes(parts.test["label"], "test")

    assert parts.fit is not None and parts.validation is not None
    _require_classes(parts.fit["label"], "fit")
    _require_classes(parts.validation["label"], "early-stopping validation")
    y_train = _class_index(parts.fit["label"])
    y_validation = _class_index(parts.validation["label"])
    y_calibration = _class_index(parts.calibration["label"])
    y_test = _class_index(parts.test["label"])
    x_train = _matrix(parts.fit)
    x_validation = _matrix(parts.validation)
    x_calibration = _matrix(parts.calibration)
    x_test = _matrix(parts.test)
    names = list(FEATURE_COLUMNS)
    classifier = _fit_booster(
        x_train,
        y_train,
        x_validation,
        y_validation,
        scan_params,
        objective="multiclass",
        feature_names=names,
        weights=_class_weights(y_train),
    )
    classifier_iteration = _best_iteration(classifier, scan_params.n_estimators)
    raw_calibration = np.asarray(classifier.predict(x_calibration, num_iteration=classifier_iteration), dtype=np.float64)
    temperature = fit_temperature(raw_calibration, y_calibration)
    horizon_train = _horizon_index(parts.fit["horizon"], scan_params.horizons)
    if set(np.unique(horizon_train).tolist()) != set(range(len(scan_params.horizons))):
        raise TrendScanError("the fit block does not contain every scan horizon")
    horizon_validation = _horizon_index(parts.validation["horizon"], scan_params.horizons)
    horizon_model = _fit_booster(
        x_train,
        horizon_train,
        x_validation,
        horizon_validation,
        scan_params,
        objective="multiclass",
        feature_names=names,
        weights=None,
        num_class=len(scan_params.horizons),
    )
    horizon_iteration = _best_iteration(horizon_model, scan_params.n_estimators)

    scanner = TrendScanner(
        feature_params,
        scan_params,
        classifier,
        temperature=temperature,
        classifier_iteration=classifier_iteration,
        horizon_model=horizon_model,
        horizon_iteration=horizon_iteration,
    )
    scanner.report = _build_report(
        scanner,
        frame,
        parts,
        symbol=symbol,
        timeframe=timeframe,
        x_test=x_test,
        y_test=y_test,
    )
    return scanner


def render_report(report: dict) -> str:
    """Markdown calibration report."""

    label = report["label"]
    series = report["series"]
    lines = [
        "# Trend scanner calibration",
        "",
        f"Scanner {report['scanner_version']} on feature spec {report['feature_spec_version']}.",
        "",
        "## Label",
        "",
        f"`{label['formula']}`",
        "",
        (
            "Lookforward horizons"
            + (f" on {series['timeframe']} bars" if series["timeframe"] else "")
            + f": {', '.join(str(horizon) for horizon in label['horizons'])}. "
            f"The neutral band is ±{label['z_min']:g} trailing-volatility standard deviations."
        ),
        "",
        "## Sample",
        "",
        (
            f"{series['rows']} bars"
            + (f" of {series['symbol']} {series['timeframe']}" if series["symbol"] else "")
            + f", from {series['first_open_time_utc']} to {series['last_open_time_utc']}."
        ),
        (
            f"{series['label_rows']} bars have a forward label. "
            f"{series['model_rows']} of them also have a complete feature row. "
            f"The purge drops {report['splits']['purged_train']} train bars and "
            f"{report['splits']['purged_calibration']} calibration bars whose labels reach the next block."
        ),
        "",
        "| split | rows | first | last | bearish | neutral | bullish |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for name in ("train", "calibration", "test"):
        block = report["splits"][name]
        share = block["class_share"]
        lines.append(
            f"| {name} | {block['rows']} | {block['first_open_time_utc']} | {block['last_open_time_utc']} | "
            f"{share['bearish']:.3f} | {share['neutral']:.3f} | {share['bullish']:.3f} |"
        )
    if "early_stopping_validation" in report["splits"]:
        block = report["splits"]["early_stopping_validation"]
        lines.extend(["", f"Early stopping uses a separate chronological validation block "
                      f"({block['rows']} rows, {block['first_open_time_utc']} through "
                      f"{block['last_open_time_utc']}); "
                      f"{report['splits']['purged_fit']} fit rows were purged at that boundary."])
    calibration = report["calibration"]
    lines.extend(
        [
            "",
            "## Probability calibration",
            "",
            (
                f"Temperature {calibration['temperature']:.4f} was fit on the calibration block. "
                "A value above 1 softens the class probabilities. Test scores below use that temperature."
            ),
            "",
            "| | log loss | brier | ECE |",
            "| --- | ---: | ---: | ---: |",
            (
                f"| before | {calibration['log_loss_before']:.4f} | {calibration['brier_before']:.4f} | "
                f"{calibration['ece_before']:.4f} |"
            ),
            (
                f"| after | {calibration['log_loss_after']:.4f} | {calibration['brier_after']:.4f} | "
                f"{calibration['ece_after']:.4f} |"
            ),
            "",
            "The log loss, Brier score, ECE and reliability below are evaluated on the test block.",
            "",
            "Reliability of the temperature-scaled confidence on the test block:",
            "",
            "| confidence bin | rows | accuracy | mean confidence |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in calibration["reliability"]:
        if not row["rows"]:
            continue
        lines.append(
            f"| {row['bin_low']:.2f}–{row['bin_high']:.2f} | {row['rows']} | "
            f"{row['accuracy']:.3f} | {row['confidence']:.3f} |"
        )
    holdout = report["test"]["model"]
    lines.extend(
        [
            "",
            "## Test classification",
            "",
            (
                f"Accuracy {holdout['accuracy']:.3f}, balanced accuracy {holdout['balanced_accuracy']:.3f}, "
                f"macro F1 {holdout['macro_f1']:.3f}."
            ),
            (
                f"When the model names a direction it is right "
                f"{_fmt_rate(holdout['directional_precision'])} of the time. "
                f"It recovers {_fmt_rate(holdout['directional_recall'])} of the bars whose label has a direction."
            ),
            "",
            "| class | precision | recall | f1 | support |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in CLASS_NAMES:
        item = holdout["per_class"][name]
        lines.append(
            f"| {name} | {_fmt_rate(item['precision'])} | {_fmt_rate(item['recall'])} | "
            f"{_fmt_rate(item['f1'])} | {item['support']} |"
        )
    lines.extend(
        [
            "",
            "Confusion matrix, rows are the label and columns are the prediction, ordered bearish, neutral, bullish:",
            "",
            "| | bearish | neutral | bullish |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for name, row in zip(CLASS_NAMES, holdout["confusion"]):
        lines.append(f"| {name} | {row[0]} | {row[1]} | {row[2]} |")
    strength = report["strength"]
    lines.extend(
        [
            "",
            "## Strength",
            "",
            (
                "Strength is P(bullish) - P(bearish) after temperature scaling. "
                "A bullish lean is positive and a bearish lean is negative."
            ),
            (
                f"On the test block its Pearson correlation with the scanned volatility-scaled return is "
                f"{_fmt_rate(strength['pearson'])} and its Spearman correlation is {_fmt_rate(strength['spearman'])}."
            ),
            "",
            "Mean scanned return by the trend the model called:",
            "",
            "| prediction | rows | mean strength | mean realized z |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for name in CLASS_NAMES:
        row = strength["by_prediction"][name]
        lines.append(
            f"| {name} | {row['rows']} | {row['mean_strength']:.3f} | {row['mean_realized']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Test bars grouped by strength:",
            "",
            "| bin | rows | mean strength | mean realized z |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in strength["reliability"]:
        lines.append(
            f"| {row['bin_low']:.3f}–{row['bin_high']:.3f} | {row['rows']} | "
            f"{row['mean_strength']:.3f} | {row['mean_realized']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Rules on the same test labels",
            "",
            (
                f"The EMA rule is the sign of `ema_dist` outside ±{report['rules']['ema_tau']:g} ATR. "
                f"The depth ribbon fires when `|dstack|` reaches {report['rules']['ribbon_depth']}. "
                f"The full ribbon fires only on a {report['rules']['full_stack']}-long stack. "
                "Class frequency repeats the most common training class. "
                "Trend persistence repeats the strongest completed backward scan."
            ),
            "",
            "| rule | accuracy | balanced accuracy | macro F1 | directional precision | directional recall |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    comparison = [("model", holdout)]
    comparison.extend(
        (name, report["test"]["baselines"][name])
        for name in ("ema", "ribbon_depth", "ribbon_full", "class_frequency", "trend_persistence")
        if name in report["test"]["baselines"]
    )
    for name, item in comparison:
        lines.append(
            f"| {name} | {_fmt_rate(item['accuracy'])} | {_fmt_rate(item['balanced_accuracy'])} | "
            f"{_fmt_rate(item['macro_f1'])} | {_fmt_rate(item['directional_precision'])} | "
            f"{_fmt_rate(item['directional_recall'])} |"
        )
    lines.extend([
        "", "## Directional diagnostics", "",
        f"Directional coverage: {_fmt_rate(holdout['directional_coverage'])}; "
        f"opposite-direction rate among directional predictions: "
        f"{_fmt_rate(holdout['opposite_direction_rate'])}.",
        "", "## Feature gain", "", "Share of split gain in the classifier:", ""
    ])
    lines.extend(_importance_table(report["importance"]))
    horizon_bits = ", ".join(
        f"{item['horizon']:g} bars {item['share']:.1%}" for item in report["test"]["chosen_horizon"]
    )
    lines.extend(
        [
            "",
            "## Holdout",
            "",
            (
                "The test block is scored once, after temperature was fit on calibration. "
                "The gate is out-of-sample calibration, macro F1, and a higher macro F1 than "
                "the training class frequency and the backward trend-persistence rule. "
                f"On the test labels the scan chose {horizon_bits}. "
                "Adjacent labels share future closes, so the row count is larger than the number of independent trends."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the trend scanner on stored candles.")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--market", default="usdm")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)
    parser.add_argument("--output", default="models/trend_scanner")
    args = parser.parse_args(argv)
    store = FeatureStore(args.root)
    candles = store.read(args.exchange, args.market, args.symbol, args.timeframe)
    if candles.empty:
        raise TrendScanError(f"no candles stored for {args.symbol} {args.timeframe}")
    scanner = train_trend_scanner(candles, symbol=args.symbol, timeframe=args.timeframe)
    path = scanner.save(args.output)
    report = scanner.report
    model = report["test"]["model"]
    print(
        f"saved {path} | test accuracy {model['accuracy']:.3f} "
        f"balanced {model['balanced_accuracy']:.3f} "
        f"ECE {report['calibration']['ece_after']:.3f}"
    )


def _ordered_horizons(horizons: tuple[int, ...]) -> tuple[int, ...]:
    if not horizons:
        raise TrendScanError("horizons must be positive integer bar counts")
    ordered = []
    for horizon in horizons:
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise TrendScanError("horizons must be positive integer bar counts")
        ordered.append(horizon)
    if len(set(ordered)) != len(ordered):
        raise TrendScanError("horizons must be unique")
    return tuple(sorted(ordered))


def market_structure_features(candles: pd.DataFrame) -> pd.DataFrame:
    """Intermediate structure known when the bar closes."""

    high = candles["high"].to_numpy(dtype=np.float64)
    low = candles["low"].to_numpy(dtype=np.float64)
    close = candles["close"].to_numpy(dtype=np.float64)
    ranges = wilder_atr(high, low, close, ATR_LENGTH)
    swings = DirectionalChange(2.5, "intermediate").detect(candles, ranges)
    states = read_structure(candles, swings)
    count = len(candles)
    side = np.zeros(count, dtype=np.float64)
    persistence = np.zeros(count, dtype=np.float64)
    strength = np.zeros(count, dtype=np.float64)
    bos = np.zeros(count, dtype=np.float64)
    choch = np.zeros(count, dtype=np.float64)
    retracement = np.zeros(count, dtype=np.float64)
    for state in states:
        index = state.index
        side[index] = 1.0 if state.structure == "bullish" else -1.0 if state.structure == "bearish" else 0.0
        persistence[index] = float(state.persistence)
        strength[index] = float(state.strength)
        bos[index] = 1.0 if state.bos == "up" else -1.0 if state.bos == "down" else 0.0
        choch[index] = 1.0 if state.choch == "up" else -1.0 if state.choch == "down" else 0.0
        if state.retracement is not None and np.isfinite(state.retracement):
            retracement[index] = float(state.retracement)
    return pd.DataFrame(
        {
            "structure_side": side,
            "structure_persistence": persistence,
            "structure_strength": strength,
            "structure_bos": bos,
            "structure_choch": choch,
            "structure_retracement": retracement,
        }
    )


def _class_probability(probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Probability of the named class. Missing labels stay missing."""

    out = np.full(labels.shape, np.nan, dtype=np.float64)
    known = np.isfinite(labels) & np.isfinite(probabilities).all(axis=1)
    rows = np.flatnonzero(known)
    if rows.size == 0:
        return out
    index = np.array([CLASS_INDEX[int(labels[row])] for row in rows], dtype=np.int64)
    out[rows] = probabilities[rows, index]
    return out


def _horizon_index(horizons: pd.Series, ordered: tuple[int, ...]) -> np.ndarray:
    mapping = {float(horizon): index for index, horizon in enumerate(ordered)}
    values = horizons.to_numpy(dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise TrendScanError("a training row has no scan horizon")
    try:
        index = np.array([mapping[float(value)] for value in values], dtype=np.int64)
    except KeyError as exc:
        raise TrendScanError("a scan horizon is outside the configured set") from exc
    return index


def _scaled_backward(log_close: np.ndarray, realized_vol: np.ndarray, horizon: int) -> np.ndarray:
    """Volatility-scaled log return of the window that ends at each bar."""

    out = np.full(log_close.shape, np.nan)
    if log_close.size <= horizon:
        return out
    backward = log_close[horizon:] - log_close[:-horizon]
    scale = realized_vol[horizon:] * np.sqrt(horizon)
    known = np.isfinite(backward) & np.isfinite(scale) & (scale > 0)
    out[horizon:][known] = backward[known] / scale[known]
    return out


def _scaled_forward(log_close: np.ndarray, realized_vol: np.ndarray, horizon: int) -> np.ndarray:
    out = np.full(log_close.shape, np.nan)
    if log_close.size <= horizon:
        return out
    forward = log_close[horizon:] - log_close[:-horizon]
    scale = realized_vol[:-horizon] * np.sqrt(horizon)
    known = np.isfinite(forward) & np.isfinite(scale) & (scale > 0)
    out[: forward.size][known] = forward[known] / scale[known]
    return out


def _ordered_candles(candles: pd.DataFrame) -> pd.DataFrame:
    required = ("open_time_ms", "available_at_ms", "open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in candles.columns]
    if missing:
        raise TrendScanError(f"candles are missing {', '.join(missing)}")
    frame = candles.loc[:, list(required)].copy()
    return frame.sort_values(["open_time_ms", "available_at_ms"], kind="mergesort").reset_index(drop=True)


def _eligible(frame: pd.DataFrame) -> pd.DataFrame:
    required = ("bar_index", "label", "strength_target", "open_time_ms", *FEATURE_COLUMNS)
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise TrendScanError(f"labeled frame is missing {', '.join(missing)}")
    matrix = frame.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    label = frame["label"].to_numpy(dtype=np.float64)
    strength = frame["strength_target"].to_numpy(dtype=np.float64)
    known = np.isfinite(matrix).all(axis=1) & np.isfinite(label) & np.isfinite(strength)
    if not known.any():
        raise TrendScanError("no bar has both a complete feature row and a forward label")
    return frame.loc[known].reset_index(drop=True)


def _matrix(frame: pd.DataFrame) -> np.ndarray:
    missing = [name for name in FEATURE_COLUMNS if name not in frame.columns]
    if missing:
        raise TrendScanError(f"feature frame is missing {', '.join(missing)}")
    return frame.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)


def _class_index(labels: pd.Series) -> np.ndarray:
    return np.array([CLASS_INDEX[int(value)] for value in labels.to_numpy()], dtype=np.int64)


def _class_weights(y_index: np.ndarray) -> np.ndarray:
    counts = np.bincount(y_index, minlength=3).astype(np.float64)
    if np.any(counts == 0):
        raise TrendScanError("class weights need every trend class in the training block")
    per_class = counts.sum() / (3.0 * counts)
    return per_class[y_index]


def _require_classes(labels: pd.Series, name: str) -> None:
    present = {int(value) for value in labels.to_numpy()}
    if present != {-1, 0, 1}:
        found = ", ".join(str(value) for value in sorted(present))
        raise TrendScanError(f"the {name} block is missing a trend class (found {found})")


def _fit_booster(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    params: TrendScanParams,
    *,
    objective: str,
    feature_names: list[str],
    weights: np.ndarray | None,
    num_class: int = 3,
) -> lgb.Booster:
    train = lgb.Dataset(
        x_train,
        label=y_train,
        weight=weights,
        feature_name=feature_names,
        free_raw_data=False,
    )
    valid = lgb.Dataset(
        x_valid,
        label=y_valid,
        reference=train,
        feature_name=feature_names,
        free_raw_data=False,
    )
    booster_params = {
        "objective": objective,
        "learning_rate": params.learning_rate,
        "num_leaves": params.num_leaves,
        "min_child_samples": params.min_child_samples,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": params.seed,
        "bagging_seed": params.seed,
        "feature_fraction_seed": params.seed,
        "verbosity": -1,
        "force_col_wise": True,
        "num_threads": 0,
    }
    if objective == "multiclass":
        booster_params["num_class"] = num_class
        booster_params["metric"] = "multi_logloss"
    else:
        booster_params["metric"] = "l2"
    return lgb.train(
        booster_params,
        train,
        num_boost_round=params.n_estimators,
        valid_sets=[valid],
        valid_names=["calibration"],
        callbacks=[
            lgb.early_stopping(params.early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )


def _best_iteration(booster: lgb.Booster, fallback: int) -> int:
    iteration = int(booster.best_iteration or 0)
    if iteration < 1:
        return int(fallback)
    return iteration


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _nll(logits: np.ndarray, y_index: np.ndarray, temperature: float) -> float:
    probabilities = _softmax(logits / temperature)
    chosen = probabilities[np.arange(y_index.size), y_index]
    return float(-np.mean(np.log(np.clip(chosen, 1e-15, 1.0))))


def _log_loss(proba: np.ndarray, y_index: np.ndarray) -> float:
    chosen = proba[np.arange(y_index.size), y_index]
    return float(-np.mean(np.log(np.clip(chosen, 1e-15, 1.0))))


def _brier(proba: np.ndarray, y_index: np.ndarray) -> float:
    one_hot = np.zeros_like(proba)
    one_hot[np.arange(y_index.size), y_index] = 1.0
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def _importance(booster: lgb.Booster, iteration: int) -> list[dict]:
    gain = booster.feature_importance(importance_type="gain", iteration=iteration).astype(np.float64)
    total = float(gain.sum()) or 1.0
    order = np.argsort(-gain)
    return [
        {"feature": FEATURE_COLUMNS[int(index)], "gain_share": float(gain[int(index)] / total)}
        for index in order
        if gain[int(index)] > 0
    ]


def _build_report(
    scanner: TrendScanner,
    frame: pd.DataFrame,
    parts: SampleSplit,
    *,
    symbol: str | None,
    timeframe: str | None,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    raw_test = np.asarray(
        scanner.classifier.predict(x_test, num_iteration=scanner.classifier_iteration),
        dtype=np.float64,
    )
    scaled_test = apply_temperature(raw_test, scanner.temperature)
    y_labels = parts.test["label"].to_numpy(dtype=np.int64)
    predicted = np.asarray(CLASS_LABELS, dtype=np.int64)[np.argmax(scaled_test, axis=1)]
    model_metrics = classification_metrics(y_labels, predicted, scaled_test)
    ece_before, _ = expected_calibration_error(raw_test, y_test)
    ece_after, reliability = expected_calibration_error(scaled_test, y_test)
    signed = scaled_test[:, 2] - scaled_test[:, 0]
    realized = parts.test["strength_target"].to_numpy(dtype=np.float64)
    baselines = {
        "ema": classification_metrics(y_labels, parts.test["ema_rule"].to_numpy(dtype=np.int64)),
        "ribbon_depth": classification_metrics(y_labels, parts.test["ribbon_depth_rule"].to_numpy(dtype=np.int64)),
        "ribbon_full": classification_metrics(y_labels, parts.test["ribbon_full_rule"].to_numpy(dtype=np.int64)),
        "class_frequency": classification_metrics(
            y_labels,
            class_frequency_baseline(parts.train["label"].to_numpy(dtype=np.int64), len(parts.test)),
        ),
        "trend_persistence": classification_metrics(
            y_labels,
            parts.test["persistence_label"].to_numpy(dtype=np.int64),
        ),
    }
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    labeled = int(np.isfinite(frame["label"].to_numpy(dtype=np.float64)).sum())
    return {
        "scanner_version": SCANNER_VERSION,
        "feature_spec_version": spec_version(scanner.feature_params),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "series": {
            "symbol": symbol,
            "timeframe": timeframe,
            "rows": int(len(frame)),
            "label_rows": labeled,
            "model_rows": int(
                len(parts.train) + len(parts.calibration) + len(parts.test) + parts.purged_train + parts.purged_calibration
            ),
            "first_open_time_utc": format_utc(int(opens[0])),
            "last_open_time_utc": format_utc(int(opens[-1])),
        },
        "label": {
            "formula": LABEL_FORMULA,
            "horizons": list(scanner.scan_params.horizons),
            "z_min": scanner.scan_params.z_min,
        },
        "model": {
            "n_estimators": scanner.scan_params.n_estimators,
            "learning_rate": scanner.scan_params.learning_rate,
            "num_leaves": scanner.scan_params.num_leaves,
            "min_child_samples": scanner.scan_params.min_child_samples,
            "classifier_best_iteration": scanner.classifier_iteration,
            "validation_fraction": scanner.scan_params.validation_fraction,
            "class_weighting": "inverse frequency on the training block",
        },
        "splits": {
            "purged_train": parts.purged_train,
            "purged_fit": parts.purged_fit,
            "fit": _split_summary(parts.fit),
            "early_stopping_validation": _split_summary(parts.validation),
            "purged_calibration": parts.purged_calibration,
            "train": _split_summary(parts.train),
            "calibration": _split_summary(parts.calibration),
            "test": _split_summary(parts.test),
        },
        "calibration": {
            "temperature": scanner.temperature,
            "evaluation_block": "test",
            "log_loss_before": _log_loss(raw_test, y_test),
            "log_loss_after": model_metrics["log_loss"],
            "brier_before": _brier(raw_test, y_test),
            "brier_after": model_metrics["brier"],
            "ece_before": ece_before,
            "ece_after": ece_after,
            "reliability": reliability,
        },
        "strength": {
            "definition": "P(bullish) - P(bearish) after temperature scaling",
            "pearson": _pearson(signed, realized),
            "spearman": _spearman(signed, realized),
            "by_prediction": _strength_by_prediction(predicted, signed, realized),
            "reliability": _strength_bins(signed, realized),
        },
        "rules": {
            "ema_tau": scanner.scan_params.ema_tau,
            "ribbon_depth": scanner.scan_params.ribbon_depth,
            "full_stack": FULL_STACK,
        },
        "test": {
            "model": model_metrics,
            "baselines": baselines,
            "chosen_horizon": _horizon_share(parts.test["horizon"]),
        },
        "gate": {
            "ece": ece_after,
            "macro_f1": model_metrics["macro_f1"],
            "class_frequency_macro_f1": baselines["class_frequency"]["macro_f1"],
            "trend_persistence_macro_f1": baselines["trend_persistence"]["macro_f1"],
            "beats_class_frequency": model_metrics["macro_f1"] > baselines["class_frequency"]["macro_f1"],
            "beats_trend_persistence": model_metrics["macro_f1"] > baselines["trend_persistence"]["macro_f1"],
        },
        "importance": _importance(scanner.classifier, scanner.classifier_iteration),
    }


def _split_summary(frame: pd.DataFrame) -> dict:
    labels = frame["label"].to_numpy(dtype=np.int64)
    count = int(labels.size)
    share = {name: float(np.mean(labels == label)) for label, name in zip(CLASS_LABELS, CLASS_NAMES)}
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    return {
        "rows": count,
        "first_open_time_utc": format_utc(int(opens[0])),
        "last_open_time_utc": format_utc(int(opens[-1])),
        "class_share": share,
    }


def _horizon_share(horizons: pd.Series) -> list[dict]:
    values = horizons.to_numpy(dtype=np.float64)
    known = values[np.isfinite(values)]
    if known.size == 0:
        return []
    unique, counts = np.unique(known, return_counts=True)
    return [
        {"horizon": float(horizon), "rows": int(count), "share": float(count / known.size)}
        for horizon, count in zip(unique, counts)
    ]


def _strength_by_prediction(predicted: np.ndarray, signed: np.ndarray, realized: np.ndarray) -> dict:
    summary = {}
    for label, name in zip(CLASS_LABELS, CLASS_NAMES):
        mask = predicted == label
        summary[name] = {
            "rows": int(mask.sum()),
            "mean_strength": float(signed[mask].mean()) if mask.any() else None,
            "mean_realized": float(realized[mask].mean()) if mask.any() else None,
        }
    return summary


def _strength_bins(predicted: np.ndarray, realized: np.ndarray, bins: int = 8) -> list[dict]:
    edges = np.unique(np.quantile(predicted, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 2:
        return [
            {
                "bin_low": float(predicted[0]),
                "bin_high": float(predicted[0]),
                "rows": int(predicted.size),
                "mean_strength": float(np.mean(predicted)),
                "mean_realized": float(np.mean(realized)),
            }
        ]
    rows = []
    for index in range(edges.size - 1):
        if index == edges.size - 2:
            mask = (predicted >= edges[index]) & (predicted <= edges[index + 1])
        else:
            mask = (predicted >= edges[index]) & (predicted < edges[index + 1])
        if not mask.any():
            continue
        rows.append(
            {
                "bin_low": float(edges[index]),
                "bin_high": float(edges[index + 1]),
                "rows": int(mask.sum()),
                "mean_strength": float(predicted[mask].mean()),
                "mean_realized": float(realized[mask].mean()),
            }
        )
    return rows


def _pearson(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.size < 2 or float(np.std(left)) == 0.0 or float(np.std(right)) == 0.0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    ranked_left = pd.Series(left).rank(method="average").to_numpy(dtype=np.float64)
    ranked_right = pd.Series(right).rank(method="average").to_numpy(dtype=np.float64)
    return _pearson(ranked_left, ranked_right)


def _fmt_rate(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.3f}"


def _importance_table(rows: list[dict]) -> list[str]:
    lines = ["| feature | gain share |", "| --- | ---: |"]
    for item in rows[:12]:
        lines.append(f"| {item['feature']} | {item['gain_share']:.3f} |")
    return lines


if __name__ == "__main__":
    main()
