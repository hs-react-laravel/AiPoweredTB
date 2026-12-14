"""Gaussian direction probabilities for 1, 4, and 8 bars ahead.

The label is the forward close change measured in ATR. At bar ``t``

```
r_h(t) = (close[t + h] - close[t]) / ATR[t]
```

``ATR[t]`` is the Wilder ATR already fixed by the feature spec, so the scale
is known when the bar closes. The forward close is the only future input.
The bar is up when ``r_h`` is at least ``band``, down when it is at most
``-band``, and sideways inside that band. Bars without a forward close, or
with a missing or non-positive ATR, stay unlabeled. Each horizon has its
own label.

The classifier models the point-in-time feature row as a class-conditional
Gaussian and turns that density into ``P(down)``, ``P(sideways)``, and
``P(up)``. Three covariances are fit on the same training rows:

- ``gaussian`` mixes each class covariance with the pooled covariance, then
  shrinks the mix toward a spherical target. This is the model
  ``predict_proba`` returns.
- ``lda`` uses one pooled covariance.
- ``qda`` keeps a separate covariance per class.

A ridge keeps every matrix positive definite. Training, validation, and
test are chronological. Forward-label overlap is purged at each boundary.
A scalar temperature is fit on the validation block by minimizing log loss.
Log loss, Brier score, balanced accuracy, and calibration are scored once
on the test block.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from data.availability import format_utc
from data.errors import DataError
from feature_store import FeatureStore
from features.indicators import atr as wilder_atr
from features.pipeline import FeaturePipeline
from features.spec import FeatureParams, spec_version

DIRECTION_VERSION = "1.0.0"
CLASS_LABELS = (-1, 0, 1)
CLASS_NAMES = ("down", "sideways", "up")
CLASS_INDEX = {-1: 0, 0: 1, 1: 2}
MODEL_KINDS = ("gaussian", "lda", "qda")
PRIMARY_MODEL = "gaussian"

# Point-in-time ribbon, swing structure, momentum, volatility, and volume.
FEATURE_COLUMNS = (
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

LABEL_FORMULA = (
    "r_h(t) = (close[t+h] - close[t]) / ATR[t]; "
    "ATR is Wilder ATR known at t; "
    "up if r_h >= band, down if r_h <= -band, otherwise sideways"
)


class DirectionError(DataError):
    """Direction labels or the Gaussian discriminant cannot be built."""


@dataclass(frozen=True)
class DirectionParams:
    """Horizons, the ATR band, covariance shrinkage, and the chronological split."""

    horizons: tuple[int, ...] = (1, 4, 8)
    band: float = 0.5
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    gaussian_lambda: float = 0.5
    gaussian_gamma: float = 0.1
    lda_gamma: float = 0.1
    qda_gamma: float = 0.2
    min_covar: float = 1e-4

    def validate(self) -> None:
        _require_horizons(self.horizons)
        if not np.isfinite(self.band) or self.band <= 0:
            raise DirectionError("band must be a positive finite ATR multiple")
        fractions = (self.train_fraction, self.validation_fraction)
        if any(not np.isfinite(value) or value <= 0 for value in fractions):
            raise DirectionError("train and validation fractions must be positive")
        if self.train_fraction + self.validation_fraction >= 1:
            raise DirectionError("train and validation fractions must leave a test block")
        for name, value in (
            ("gaussian_lambda", self.gaussian_lambda),
            ("gaussian_gamma", self.gaussian_gamma),
            ("lda_gamma", self.lda_gamma),
            ("qda_gamma", self.qda_gamma),
        ):
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise DirectionError(f"{name} must be from 0 through 1")
        if not np.isfinite(self.min_covar) or self.min_covar <= 0:
            raise DirectionError("min_covar must be a positive finite variance floor")

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["horizons"] = list(self.horizons)
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> DirectionParams:
        data = dict(payload)
        data["horizons"] = tuple(int(horizon) for horizon in data["horizons"])
        params = cls(**data)
        params.validate()
        return params


@dataclass
class GaussianFit:
    """One class-conditional Gaussian, including the scale of its training rows."""

    kind: str
    center: np.ndarray
    scale: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    priors: np.ndarray
    temperature: float

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "means": self.means.tolist(),
            "covariances": self.covariances.tolist(),
            "priors": self.priors.tolist(),
            "temperature": float(self.temperature),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> GaussianFit:
        fit = cls(
            kind=str(payload["kind"]),
            center=np.asarray(payload["center"], dtype=np.float64),
            scale=np.asarray(payload["scale"], dtype=np.float64),
            means=np.asarray(payload["means"], dtype=np.float64),
            covariances=np.asarray(payload["covariances"], dtype=np.float64),
            priors=np.asarray(payload["priors"], dtype=np.float64),
            temperature=float(payload["temperature"]),
        )
        _check_fit(fit)
        return fit


@dataclass(frozen=True)
class SampleSplit:
    """Purged train, validation, and test rows for one horizon."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    purged_train: int
    purged_validation: int


def probability_columns(horizons: tuple[int, ...]) -> list[str]:
    """Columns ``predict`` returns, in order, for these horizons."""

    columns = ["open_time_ms", "available_at_ms"]
    for horizon in horizons:
        columns.extend(
            [
                f"p_down_{horizon}",
                f"p_sideways_{horizon}",
                f"p_up_{horizon}",
                f"direction_{horizon}",
                f"direction_name_{horizon}",
            ]
        )
    return columns


def direction_labels(
    close: np.ndarray,
    atr: np.ndarray,
    horizons: tuple[int, ...],
    band: float,
) -> pd.DataFrame:
    """ATR-scaled forward return and the up / sideways / down label for each horizon.

    ``atr`` aligns with ``close`` and is treated as known at that bar.
    """

    close = np.asarray(close, dtype=np.float64)
    atr = np.asarray(atr, dtype=np.float64)
    if close.ndim != 1 or atr.ndim != 1 or close.shape != atr.shape:
        raise DirectionError("ATR must be one value per close")
    ordered = _require_horizons(horizons)
    if not np.isfinite(band) or band <= 0:
        raise DirectionError("band must be a positive finite ATR multiple")
    data: dict[str, np.ndarray] = {}
    for horizon in ordered:
        scaled = _scaled_forward_return(close, atr, horizon)
        data[f"return_{horizon}"] = scaled
        data[f"label_{horizon}"] = _classify(scaled, band)
    return pd.DataFrame(data)


def direction_metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray) -> dict:
    """Log loss, Brier score, and balanced accuracy for labels in {-1, 0, 1}."""

    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    probabilities = np.asarray(proba, dtype=np.float64)
    if actual.shape != predicted.shape:
        raise DirectionError("predictions and labels must have the same length")
    if actual.ndim != 1 or actual.size == 0:
        raise DirectionError("metrics need at least one label")
    if probabilities.shape != (actual.size, 3):
        raise DirectionError("probabilities must have one down, sideways, and up value per label")
    actual_index = _labels_to_index(actual)
    predicted_index = _labels_to_index(predicted)
    matrix = np.zeros((3, 3), dtype=np.int64)
    np.add.at(matrix, (actual_index, predicted_index), 1)
    total = int(matrix.sum())
    per_class = {}
    recalls = []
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
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return {
        "rows": total,
        "log_loss": _log_loss(probabilities, actual_index),
        "brier": _brier(probabilities, actual_index),
        "accuracy": float(np.trace(matrix) / total),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
        "per_class": per_class,
        "confusion": matrix.tolist(),
    }


def expected_calibration_error(proba: np.ndarray, y_index: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    """Confidence ECE and the reliability table. ``y_index`` is 0, 1, or 2."""

    probabilities = np.asarray(proba, dtype=np.float64)
    actual = np.asarray(y_index, dtype=np.int64)
    if probabilities.ndim != 2 or probabilities.shape[1] != 3 or probabilities.shape[0] != actual.shape[0]:
        raise DirectionError("calibration needs one probability row per class index")
    if actual.size == 0:
        raise DirectionError("calibration needs at least one row")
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


def fit_temperature(log_joint: np.ndarray, y_index: np.ndarray) -> float:
    """Scalar temperature that minimizes validation log loss. ``1`` is kept when it wins."""

    scores = np.asarray(log_joint, dtype=np.float64)
    actual = np.asarray(y_index, dtype=np.int64)
    if scores.ndim != 2 or scores.shape[1] != 3 or scores.shape[0] != actual.shape[0] or actual.size == 0:
        raise DirectionError("temperature fitting needs one score row per class index")

    def loss(temperature: float) -> float:
        return _log_loss(_softmax(scores / temperature), actual)

    grid = np.exp(np.linspace(np.log(0.05), np.log(10.0), 80))
    best = float(grid[int(np.argmin([loss(float(temperature)) for temperature in grid]))])
    local = np.linspace(best * 0.85, best * 1.15, 41)
    local = local[(local >= 0.05) & (local <= 10.0)]
    best = float(local[int(np.argmin([loss(float(temperature)) for temperature in local]))])
    if loss(1.0) <= loss(best) + 1e-12:
        return 1.0
    return best


def fit_discriminant(
    features: np.ndarray,
    y_index: np.ndarray,
    kind: str,
    params: DirectionParams,
) -> GaussianFit:
    """Fit one Gaussian discriminant. ``y_index`` is 0 down, 1 sideways, 2 up.

    Features are raw training rows. The fit stores that block's mean and
    scale and estimates the class Gaussians on the standardized rows.
    """

    params.validate()
    if kind not in MODEL_KINDS:
        raise DirectionError(f"model kind must be one of {', '.join(MODEL_KINDS)}")
    matrix = np.asarray(features, dtype=np.float64)
    labels = np.asarray(y_index, dtype=np.int64)
    if matrix.ndim != 2 or labels.ndim != 1 or matrix.shape[0] != labels.shape[0]:
        raise DirectionError("each training row needs one class index")
    if matrix.shape[0] == 0 or not np.isfinite(matrix).all():
        raise DirectionError("training features must be finite")
    if set(np.unique(labels).tolist()) != {0, 1, 2}:
        raise DirectionError("training labels must include down, sideways, and up")
    center, scale, scaled = _standardize_fit(matrix)
    means, covs, pooled, priors = _moments(scaled, labels)
    if kind == "lda":
        shared = _ridge(pooled, params.lda_gamma, params.min_covar)
        covariances = np.stack([shared, shared, shared])
    elif kind == "qda":
        covariances = np.stack([_ridge(cov, params.qda_gamma, params.min_covar) for cov in covs])
    else:
        mixed = [(1.0 - params.gaussian_lambda) * cov + params.gaussian_lambda * pooled for cov in covs]
        covariances = np.stack([_ridge(cov, params.gaussian_gamma, params.min_covar) for cov in mixed])
    fit = GaussianFit(
        kind=kind,
        center=center,
        scale=scale,
        means=means,
        covariances=covariances,
        priors=priors,
        temperature=1.0,
    )
    _check_fit(fit)
    return fit


def class_probabilities(
    features: np.ndarray,
    fit: GaussianFit,
    *,
    temperature: float | None = None,
) -> np.ndarray:
    """Calibrated class probabilities. Columns are down, sideways, up.

    ``features`` use the same raw units as the rows the fit was trained on.
    Pass ``temperature`` to score the unscaled Gaussian; the default is the
    temperature stored on the fit.
    """

    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != fit.means.shape[1]:
        raise DirectionError("features must have one column per fitted input")
    if matrix.shape[0] and not np.isfinite(matrix).all():
        raise DirectionError("class probabilities need finite features")
    scale = fit.temperature if temperature is None else float(temperature)
    if not np.isfinite(scale) or scale <= 0:
        raise DirectionError("temperature must be a positive finite number")
    if matrix.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    standardized = (matrix - fit.center) / fit.scale
    return _softmax(_log_joint(standardized, fit) / scale)


def assemble_frame(
    candles: pd.DataFrame,
    feature_params: FeatureParams | None = None,
    direction_params: DirectionParams | None = None,
) -> pd.DataFrame:
    """Point-in-time features plus an ATR-scaled label for every horizon."""

    feature_params = feature_params or FeatureParams()
    direction_params = direction_params or DirectionParams()
    feature_params.validate()
    direction_params.validate()
    ordered = _ordered_candles(candles)
    close = ordered["close"].to_numpy(dtype=np.float64)
    scale = wilder_atr(
        ordered["high"].to_numpy(dtype=np.float64),
        ordered["low"].to_numpy(dtype=np.float64),
        close,
        feature_params.atr_length,
    )
    labels = direction_labels(close, scale, direction_params.horizons, direction_params.band)
    features = FeaturePipeline(feature_params).generate(ordered)
    if len(features) != len(ordered):
        raise DirectionError("feature rows do not match the candle rows")
    frame = features.copy()
    frame["bar_index"] = np.arange(len(frame), dtype=np.int64)
    for column in labels.columns:
        frame[column] = labels[column].to_numpy(dtype=np.float64)
    return frame


def split_samples(frame: pd.DataFrame, horizon: int, params: DirectionParams) -> SampleSplit:
    """Time-ordered split. Labels that reach the next block are purged."""

    params.validate()
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise DirectionError("horizon must be a positive integer number of bars")
    eligible = _eligible(frame, horizon)
    count = len(eligible)
    train_end = int(count * params.train_fraction)
    validation_end = int(count * (params.train_fraction + params.validation_fraction))
    if count < 3 or not (0 < train_end < validation_end < count):
        raise DirectionError("the labeled sample is too small for a train, validation, and test split")
    train = eligible.iloc[:train_end]
    validation = eligible.iloc[train_end:validation_end]
    test = eligible.iloc[validation_end:]
    validation_bar = int(validation["bar_index"].iloc[0])
    test_bar = int(test["bar_index"].iloc[0])
    train_keep = train["bar_index"].to_numpy(dtype=np.int64) + horizon < validation_bar
    validation_keep = validation["bar_index"].to_numpy(dtype=np.int64) + horizon < test_bar
    purged_train = int(np.count_nonzero(~train_keep))
    purged_validation = int(np.count_nonzero(~validation_keep))
    train = train.iloc[np.flatnonzero(train_keep)]
    validation = validation.iloc[np.flatnonzero(validation_keep)]
    if train.empty or validation.empty or test.empty:
        raise DirectionError("purging the label overlap removed a split; use a longer series or a shorter horizon")
    return SampleSplit(train, validation, test, purged_train, purged_validation)


class GaussianDirection:
    """Fitted multi-horizon Gaussian discriminant and its probability API."""

    version = DIRECTION_VERSION

    def __init__(
        self,
        feature_params: FeatureParams,
        direction_params: DirectionParams,
        fits: dict[int, dict[str, GaussianFit]],
    ) -> None:
        self.feature_params = feature_params
        self.direction_params = direction_params
        self.fits = fits
        self.report: dict | None = None

    def predict_proba(self, candles: pd.DataFrame, *, kind: str = PRIMARY_MODEL) -> dict[int, np.ndarray]:
        """Calibrated probabilities for each horizon.

        The result maps a horizon to an array of shape ``(n_bars, 3)``.
        Columns are ``P(down)``, ``P(sideways)``, and ``P(up)``, in that
        order. Rows whose features are not ready are NaN. ``kind`` is
        ``gaussian``, ``lda``, or ``qda``.
        """

        return self._probabilities(self._feature_frame(candles), kind)

    def predict(self, candles: pd.DataFrame, *, kind: str = PRIMARY_MODEL) -> pd.DataFrame:
        """One row per candle. Direction is the class with the highest probability.

        A tie goes to the earlier class: down, then sideways, then up.
        ``direction_h`` is -1, 0, or 1. The matching probabilities are the
        same values ``predict_proba`` returns for that horizon.
        """

        features = self._feature_frame(candles)
        probabilities = self._probabilities(features, kind)
        data: dict[str, np.ndarray] = {
            "open_time_ms": features["open_time_ms"].to_numpy(dtype=np.int64),
            "available_at_ms": features["available_at_ms"].to_numpy(dtype=np.int64),
        }
        label_values = np.asarray(CLASS_LABELS, dtype=np.float64)
        label_names = np.asarray(CLASS_NAMES, dtype=object)
        for horizon in self.direction_params.horizons:
            rows = probabilities[horizon]
            ready = np.isfinite(rows).all(axis=1)
            direction = np.full(len(features), np.nan)
            names = np.array([""] * len(features), dtype=object)
            if ready.any():
                chosen = np.argmax(rows[ready], axis=1)
                direction[ready] = label_values[chosen]
                names[ready] = label_names[chosen]
            data[f"p_down_{horizon}"] = rows[:, 0]
            data[f"p_sideways_{horizon}"] = rows[:, 1]
            data[f"p_up_{horizon}"] = rows[:, 2]
            data[f"direction_{horizon}"] = direction
            data[f"direction_name_{horizon}"] = names
        return pd.DataFrame(data, columns=probability_columns(self.direction_params.horizons))

    def save(self, directory: str | Path) -> Path:
        """Write the discriminants and, when a report is attached, the test scores."""

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        payload = {
            "direction_version": DIRECTION_VERSION,
            "feature_spec_version": spec_version(self.feature_params),
            "feature_params": asdict(self.feature_params),
            "direction_params": self.direction_params.to_dict(),
            "feature_columns": list(FEATURE_COLUMNS),
            "label_formula": LABEL_FORMULA,
            "class_order": list(CLASS_NAMES),
            "class_labels": list(CLASS_LABELS),
            "primary_model": PRIMARY_MODEL,
            "model_kinds": list(MODEL_KINDS),
            "probability_columns": ["down", "sideways", "up"],
            "horizons": [
                {
                    "horizon": horizon,
                    "fits": {kind: self.fits[horizon][kind].to_dict() for kind in MODEL_KINDS},
                }
                for horizon in self.direction_params.horizons
            ],
        }
        (path / "direction.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if self.report is not None:
            (path / "direction_report.json").write_text(
                json.dumps(self.report, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            (path / "direction_report.md").write_text(render_report(self.report), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path) -> GaussianDirection:
        path = Path(directory)
        payload = json.loads((path / "direction.json").read_text(encoding="utf-8"))
        if payload.get("direction_version") != DIRECTION_VERSION:
            raise DirectionError(f"direction version {payload.get('direction_version')} is not {DIRECTION_VERSION}")
        if list(payload.get("feature_columns", [])) != list(FEATURE_COLUMNS):
            raise DirectionError("saved feature columns do not match this classifier")
        if list(payload.get("class_order", [])) != list(CLASS_NAMES):
            raise DirectionError("saved class order does not match this classifier")
        if payload.get("primary_model") != PRIMARY_MODEL:
            raise DirectionError("saved primary model is not the regularized gaussian discriminant")
        feature_params = FeatureParams(**payload["feature_params"])
        feature_params.validate()
        if spec_version(feature_params) != payload["feature_spec_version"]:
            raise DirectionError("saved feature spec does not match these parameters")
        direction_params = DirectionParams.from_dict(payload["direction_params"])
        saved_horizons = [int(item["horizon"]) for item in payload["horizons"]]
        if saved_horizons != list(direction_params.horizons):
            raise DirectionError("saved horizons do not match the direction parameters")
        fits: dict[int, dict[str, GaussianFit]] = {}
        width = len(FEATURE_COLUMNS)
        for item in payload["horizons"]:
            horizon = int(item["horizon"])
            kind_fits = {}
            for kind in MODEL_KINDS:
                fit = GaussianFit.from_dict(item["fits"][kind])
                if fit.kind != kind:
                    raise DirectionError(f"saved {kind} fit is labeled {fit.kind}")
                if fit.center.shape != (width,):
                    raise DirectionError("saved feature scaling does not match the feature columns")
                kind_fits[kind] = fit
            fits[horizon] = kind_fits
        model = cls(feature_params, direction_params, fits)
        report_path = path / "direction_report.json"
        if report_path.is_file():
            model.report = json.loads(report_path.read_text(encoding="utf-8"))
        return model

    def _feature_frame(self, candles: pd.DataFrame) -> pd.DataFrame:
        return FeaturePipeline(self.feature_params).generate(_ordered_candles(candles))

    def _probabilities(self, features: pd.DataFrame, kind: str) -> dict[int, np.ndarray]:
        if kind not in MODEL_KINDS:
            raise DirectionError(f"model kind must be one of {', '.join(MODEL_KINDS)}")
        matrix = _matrix(features)
        ready = np.isfinite(matrix).all(axis=1)
        out: dict[int, np.ndarray] = {}
        for horizon in self.direction_params.horizons:
            fit = self.fits[horizon][kind]
            probabilities = np.full((len(features), 3), np.nan)
            if ready.any():
                probabilities[ready] = class_probabilities(matrix[ready], fit)
            out[horizon] = probabilities
        return out


def train_gaussian_direction(
    candles: pd.DataFrame,
    feature_params: FeatureParams | None = None,
    direction_params: DirectionParams | None = None,
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
) -> GaussianDirection:
    """Fit each horizon on a purged prefix, calibrate on validation, and score the test tail once."""

    feature_params = feature_params or FeatureParams()
    direction_params = direction_params or DirectionParams()
    feature_params.validate()
    direction_params.validate()
    frame = assemble_frame(candles, feature_params, direction_params)
    fits: dict[int, dict[str, GaussianFit]] = {}
    horizon_reports = []
    for horizon in direction_params.horizons:
        parts = split_samples(frame, horizon, direction_params)
        y_train = _labels_to_index(parts.train[f"label_{horizon}"].to_numpy())
        _require_two(y_train, horizon)
        x_train = _matrix(parts.train)
        kind_fits = {
            kind: fit_discriminant(x_train, y_train, kind, direction_params) for kind in MODEL_KINDS
        }
        x_validation = _matrix(parts.validation)
        y_validation = _labels_to_index(parts.validation[f"label_{horizon}"].to_numpy())
        y_test = parts.test[f"label_{horizon}"].to_numpy(dtype=np.int64)
        x_test = _matrix(parts.test)
        for fit in kind_fits.values():
            standardized = (x_validation - fit.center) / fit.scale
            fit.temperature = fit_temperature(_log_joint(standardized, fit), y_validation)
        fits[horizon] = kind_fits
        horizon_reports.append(
            _horizon_report(
                horizon,
                frame,
                parts,
                kind_fits,
                x_validation,
                x_test,
                y_test,
            )
        )
    model = GaussianDirection(feature_params, direction_params, fits)
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    model.report = {
        "direction_version": DIRECTION_VERSION,
        "feature_spec_version": spec_version(feature_params),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "series": {
            "symbol": symbol,
            "timeframe": timeframe,
            "rows": int(len(frame)),
            "first_open_time_utc": format_utc(int(opens[0])),
            "last_open_time_utc": format_utc(int(opens[-1])),
        },
        "label": {
            "formula": LABEL_FORMULA,
            "band": direction_params.band,
            "horizons": list(direction_params.horizons),
            "classes": list(CLASS_NAMES),
        },
        "model": {
            "primary": PRIMARY_MODEL,
            "baselines": ["lda", "qda"],
            "gaussian_lambda": direction_params.gaussian_lambda,
            "gaussian_gamma": direction_params.gaussian_gamma,
            "lda_gamma": direction_params.lda_gamma,
            "qda_gamma": direction_params.qda_gamma,
            "min_covar": direction_params.min_covar,
            "calibration": "temperature on the chronological validation block",
            "evaluation_block": "test",
        },
        "horizons": horizon_reports,
    }
    return model


def render_report(report: dict) -> str:
    """Markdown scores for each horizon."""

    label = report["label"]
    series = report["series"]
    lines = [
        "# Gaussian direction",
        "",
        f"Classifier {report['direction_version']} on feature spec {report['feature_spec_version']}.",
        "",
        "## Label",
        "",
        f"`{label['formula']}`",
        "",
        (
            "Horizons "
            + ", ".join(str(horizon) for horizon in label["horizons"])
            + (f" on {series['timeframe']} bars" if series["timeframe"] else "")
            + f". The sideways band is ±{label['band']:g} ATR."
        ),
        "",
        "## Sample",
        "",
        (
            f"{series['rows']} bars"
            + (f" of {series['symbol']} {series['timeframe']}" if series["symbol"] else "")
            + f", from {series['first_open_time_utc']} to {series['last_open_time_utc']}."
        ),
        "",
        (
            "The prediction API returns the regularized gaussian probabilities. "
            "LDA shares one pooled covariance. QDA keeps a covariance per class. "
            "Temperature is fit on the validation block. The table is the test block."
        ),
    ]
    for block in report["horizons"]:
        horizon = block["horizon"]
        lines.extend(["", f"## Horizon {horizon}", ""])
        lines.append(
            f"{block['labeled_rows']} bars have a forward label. "
            f"The purge drops {block['splits']['purged_train']} train bars and "
            f"{block['splits']['purged_validation']} validation bars whose labels reach the next block."
        )
        lines.extend(
            [
                "",
                "| split | rows | first | last | down | sideways | up |",
                "| --- | ---: | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for name in ("train", "validation", "test"):
            part = block["splits"][name]
            share = part["class_share"]
            lines.append(
                f"| {name} | {part['rows']} | {part['first_open_time_utc']} | {part['last_open_time_utc']} | "
                f"{share['down']:.3f} | {share['sideways']:.3f} | {share['up']:.3f} |"
            )
        primary = block["models"][PRIMARY_MODEL]
        lines.extend(
            [
                "",
                (
                    f"Validation log loss for `{PRIMARY_MODEL}` moved from "
                    f"{primary['validation']['log_loss_before']:.4f} to {primary['validation']['log_loss']:.4f} "
                    f"at temperature {primary['temperature']:.4f}."
                ),
                (
                    f"Test log loss moved from {primary['test']['log_loss_before']:.4f} to "
                    f"{primary['test']['log_loss']:.4f}. "
                    f"ECE moved from {primary['test']['ece_before']:.4f} to {primary['test']['ece']:.4f}."
                ),
                "",
                "| model | log loss | brier | balanced accuracy | ECE | temperature |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for kind in MODEL_KINDS:
            item = block["models"][kind]
            test = item["test"]
            lines.append(
                f"| {kind} | {test['log_loss']:.4f} | {test['brier']:.4f} | "
                f"{_fmt(test['balanced_accuracy'])} | {test['ece']:.4f} | {item['temperature']:.4f} |"
            )
        lines.extend(
            [
                "",
                "Reliability of the calibrated gaussian confidence on the test block:",
                "",
                "| confidence bin | rows | accuracy | mean confidence |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for row in primary["test"]["reliability"]:
            lines.append(
                f"| {row['bin_low']:.1f}–{row['bin_high']:.1f} | {row['rows']} | "
                f"{_fmt(row['accuracy'])} | {_fmt(row['confidence'])} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the Gaussian direction classifier on stored candles.")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--market", default="usdm")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)
    parser.add_argument("--output", default="models/gaussian_direction")
    args = parser.parse_args(argv)
    candles = FeatureStore(args.root).read(args.exchange, args.market, args.symbol, args.timeframe)
    if candles.empty:
        raise DirectionError(f"no candles stored for {args.symbol} {args.timeframe}")
    model = train_gaussian_direction(candles, symbol=args.symbol, timeframe=args.timeframe)
    path = model.save(args.output)
    bits = []
    for block in model.report["horizons"]:
        test = block["models"][PRIMARY_MODEL]["test"]
        bits.append(
            f"h{block['horizon']} logloss {test['log_loss']:.3f} "
            f"brier {test['brier']:.3f} bal {test['balanced_accuracy']:.3f} ece {test['ece']:.3f}"
        )
    print(f"saved {path} | " + " | ".join(bits))


def _require_horizons(horizons: tuple[int, ...]) -> tuple[int, ...]:
    if not horizons:
        raise DirectionError("horizons must include at least one lookforward")
    ordered = []
    for horizon in horizons:
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise DirectionError("each horizon must be a positive integer number of bars")
        ordered.append(horizon)
    if len(set(ordered)) != len(ordered):
        raise DirectionError("horizons must be unique")
    if tuple(sorted(ordered)) != tuple(horizons):
        raise DirectionError("horizons must be listed shortest first")
    return tuple(ordered)


def _scaled_forward_return(close: np.ndarray, atr: np.ndarray, horizon: int) -> np.ndarray:
    out = np.full(close.shape, np.nan)
    if close.size <= horizon:
        return out
    move = close[horizon:] - close[:-horizon]
    scale = atr[:-horizon]
    known = np.isfinite(move) & np.isfinite(scale) & (scale > 0)
    out[: move.size][known] = move[known] / scale[known]
    return out


def _classify(values: np.ndarray, band: float) -> np.ndarray:
    label = np.full(values.shape, np.nan)
    known = np.isfinite(values)
    label[known] = 0.0
    label[known & (values >= band)] = 1.0
    label[known & (values <= -band)] = -1.0
    return label


def _ordered_candles(candles: pd.DataFrame) -> pd.DataFrame:
    required = ("open_time_ms", "available_at_ms", "open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in candles.columns]
    if missing:
        raise DirectionError(f"candles are missing {', '.join(missing)}")
    frame = candles.loc[:, list(required)].copy()
    return frame.sort_values(["open_time_ms", "available_at_ms"], kind="mergesort").reset_index(drop=True)


def _eligible(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    label_name = f"label_{horizon}"
    required = ("bar_index", "open_time_ms", label_name, *FEATURE_COLUMNS)
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise DirectionError(f"labeled frame is missing {', '.join(missing)}")
    matrix = frame.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    label = frame[label_name].to_numpy(dtype=np.float64)
    known = np.isfinite(matrix).all(axis=1) & np.isfinite(label)
    if not known.any():
        raise DirectionError(f"no bar has both a complete feature row and a {horizon}-bar label")
    return frame.loc[known].reset_index(drop=True)


def _matrix(frame: pd.DataFrame) -> np.ndarray:
    missing = [name for name in FEATURE_COLUMNS if name not in frame.columns]
    if missing:
        raise DirectionError(f"feature frame is missing {', '.join(missing)}")
    return frame.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)


def _labels_to_index(labels: np.ndarray) -> np.ndarray:
    values = np.asarray(labels)
    if values.ndim != 1:
        raise DirectionError("class labels must be one series")
    if values.dtype.kind == "f" and not np.isfinite(values).all():
        raise DirectionError("class labels must be finite")
    index = np.full(values.shape, -1, dtype=np.int64)
    for label, position in CLASS_INDEX.items():
        index[values == label] = position
    if np.any(index < 0):
        raise DirectionError("class labels must be down (-1), sideways (0), or up (1)")
    return index


def _require_two(y_index: np.ndarray, horizon: int) -> None:
    counts = np.bincount(y_index, minlength=3)
    if np.any(counts < 2):
        found = ", ".join(f"{CLASS_NAMES[class_id]}={int(counts[class_id])}" for class_id in range(3))
        raise DirectionError(f"horizon {horizon} training block needs at least two rows of each class ({found})")


def _standardize_fit(features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = features.mean(axis=0)
    scale = features.std(axis=0, ddof=1)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    if not np.isfinite(center).all() or not np.isfinite(scale).all():
        raise DirectionError("training features must be finite")
    return center, scale, (features - center) / scale


def _moments(
    features: np.ndarray,
    y_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    counts = np.bincount(y_index, minlength=3).astype(np.int64)
    if np.any(counts < 2):
        raise DirectionError("each class needs at least two training rows to estimate a covariance")
    width = features.shape[1]
    means = np.empty((3, width), dtype=np.float64)
    covs = np.empty((3, width, width), dtype=np.float64)
    for class_id in range(3):
        block = features[y_index == class_id]
        means[class_id] = block.mean(axis=0)
        centered = block - means[class_id]
        covs[class_id] = (centered.T @ centered) / (block.shape[0] - 1)
    weights = (counts - 1).astype(np.float64)
    pooled = np.tensordot(weights, covs, axes=(0, 0)) / weights.sum()
    pooled = 0.5 * (pooled + pooled.T)
    priors = counts.astype(np.float64) / float(counts.sum())
    return means, covs, pooled, priors


def _ridge(cov: np.ndarray, gamma: float, min_covar: float) -> np.ndarray:
    matrix = 0.5 * (cov + cov.T)
    width = matrix.shape[0]
    trace = float(np.trace(matrix))
    if not np.isfinite(trace) or trace <= 0:
        target = np.eye(width)
    else:
        target = np.eye(width) * (trace / width)
    shrunk = (1.0 - gamma) * matrix + gamma * target + np.eye(width) * min_covar
    return 0.5 * (shrunk + shrunk.T)


def _log_joint(scaled: np.ndarray, fit: GaussianFit) -> np.ndarray:
    scores = np.empty((scaled.shape[0], 3), dtype=np.float64)
    for class_id in range(3):
        covariance = fit.covariances[class_id]
        sign, logdet = np.linalg.slogdet(covariance)
        if sign <= 0:
            raise DirectionError(f"{fit.kind} covariance for {CLASS_NAMES[class_id]} is not positive definite")
        diff = scaled - fit.means[class_id]
        try:
            solved = np.linalg.solve(covariance, diff.T).T
        except np.linalg.LinAlgError as exc:
            raise DirectionError(f"{fit.kind} covariance for {CLASS_NAMES[class_id]} could not be solved") from exc
        quad = np.einsum("ij,ij->i", diff, solved)
        scores[:, class_id] = np.log(fit.priors[class_id]) - 0.5 * logdet - 0.5 * quad
    return scores


def _check_fit(fit: GaussianFit) -> None:
    if fit.kind not in MODEL_KINDS:
        raise DirectionError(f"model kind must be one of {', '.join(MODEL_KINDS)}")
    width = int(fit.center.shape[0]) if fit.center.ndim == 1 else 0
    if width < 1 or fit.scale.shape != (width,) or fit.means.shape != (3, width):
        raise DirectionError("Gaussian fit shapes do not match")
    if fit.covariances.shape != (3, width, width) or fit.priors.shape != (3,):
        raise DirectionError("Gaussian fit shapes do not match")
    if not np.isfinite(fit.center).all() or not np.isfinite(fit.means).all():
        raise DirectionError("Gaussian fit contains a non-finite parameter")
    if not np.isfinite(fit.scale).all() or np.any(fit.scale <= 0):
        raise DirectionError("feature scale must be positive")
    if not np.isfinite(fit.priors).all() or np.any(fit.priors <= 0) or not np.isclose(fit.priors.sum(), 1.0):
        raise DirectionError("class priors must be positive and sum to 1")
    if not np.isfinite(fit.temperature) or fit.temperature <= 0:
        raise DirectionError("temperature must be a positive finite number")
    for class_id in range(3):
        try:
            np.linalg.cholesky(fit.covariances[class_id])
        except np.linalg.LinAlgError as exc:
            raise DirectionError(f"{fit.kind} covariance for {CLASS_NAMES[class_id]} is not positive definite") from exc


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _log_loss(proba: np.ndarray, y_index: np.ndarray) -> float:
    chosen = proba[np.arange(y_index.size), y_index]
    return float(-np.mean(np.log(np.clip(chosen, 1e-15, 1.0))))


def _brier(proba: np.ndarray, y_index: np.ndarray) -> float:
    one_hot = np.zeros_like(proba)
    one_hot[np.arange(y_index.size), y_index] = 1.0
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def _score(
    features: np.ndarray,
    y_labels: np.ndarray,
    fit: GaussianFit,
    *,
    reliability: bool,
) -> dict:
    y_index = _labels_to_index(y_labels)
    raw = class_probabilities(features, fit, temperature=1.0)
    calibrated = class_probabilities(features, fit)
    predicted = np.asarray(CLASS_LABELS, dtype=np.int64)[np.argmax(calibrated, axis=1)]
    metrics = direction_metrics(y_labels, predicted, calibrated)
    ece_before, _ = expected_calibration_error(raw, y_index)
    ece_after, table = expected_calibration_error(calibrated, y_index)
    metrics["log_loss_before"] = _log_loss(raw, y_index)
    metrics["brier_before"] = _brier(raw, y_index)
    metrics["ece_before"] = ece_before
    metrics["ece"] = ece_after
    if reliability:
        metrics["reliability"] = table
    return metrics


def _horizon_report(
    horizon: int,
    frame: pd.DataFrame,
    parts: SampleSplit,
    kind_fits: dict[str, GaussianFit],
    x_validation: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    validation_labels = parts.validation[f"label_{horizon}"].to_numpy(dtype=np.int64)
    models = {}
    for kind, fit in kind_fits.items():
        models[kind] = {
            "temperature": float(fit.temperature),
            "validation": _score(x_validation, validation_labels, fit, reliability=False),
            "test": _score(x_test, y_test, fit, reliability=kind == PRIMARY_MODEL),
        }
    return {
        "horizon": horizon,
        "labeled_rows": int(np.isfinite(frame[f"label_{horizon}"].to_numpy(dtype=np.float64)).sum()),
        "splits": {
            "purged_train": parts.purged_train,
            "purged_validation": parts.purged_validation,
            "train": _split_summary(parts.train, horizon),
            "validation": _split_summary(parts.validation, horizon),
            "test": _split_summary(parts.test, horizon),
        },
        "models": models,
    }


def _split_summary(frame: pd.DataFrame, horizon: int) -> dict:
    labels = frame[f"label_{horizon}"].to_numpy(dtype=np.int64)
    share = {name: float(np.mean(labels == label)) for label, name in zip(CLASS_LABELS, CLASS_NAMES)}
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    return {
        "rows": int(labels.size),
        "first_open_time_utc": format_utc(int(opens[0])),
        "last_open_time_utc": format_utc(int(opens[-1])),
        "class_share": share,
    }


def _fmt(value: object) -> str:
    if value is None:
        return ""
    return f"{float(value):.4f}"


if __name__ == "__main__":
    main()
