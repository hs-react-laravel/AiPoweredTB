"""Probability calibration helpers for multi-horizon event heads."""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ml.swing_classifier.multi_horizon.distribution import (
    enforce_monotonic,
    enforce_monotonic_batch,
    hazard_to_distribution,
)

CalibrationMethod = Literal["monotonic", "none", "platt", "isotonic", "hazard"]


def apply_horizon_isotonic(
    horizons: np.ndarray,
    raw_probabilities: np.ndarray,
    *,
    per_row: bool = True,
) -> np.ndarray:
    """Return monotonic cumulative probabilities for one vector or a batch."""

    raw = np.clip(np.asarray(raw_probabilities, dtype=np.float64), 0.0, 1.0)
    if not per_row or raw.ndim == 1:
        return enforce_monotonic(horizons, raw)
    return enforce_monotonic_batch(horizons, raw)


def finalize_cumulative_probabilities(
    horizons: np.ndarray,
    probability_matrix: np.ndarray,
    *,
    monotonic: bool = True,
) -> np.ndarray:
    """Optionally enforce monotonic cumulative curves on a test batch."""

    matrix = np.clip(np.asarray(probability_matrix, dtype=np.float64), 0.0, 1.0)
    if not monotonic:
        return matrix
    return apply_horizon_isotonic(horizons, matrix, per_row=True)


@dataclass
class PlattCalibrator:
    coef: float
    intercept: float

    def transform(self, scores: np.ndarray) -> np.ndarray:
        z = self.coef * np.asarray(scores, dtype=np.float64) + self.intercept
        return 1.0 / (1.0 + np.exp(-z))


def _unpenalized_logistic_regression() -> LogisticRegression:
    kwargs = {"solver": "lbfgs", "max_iter": 500}
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
        return LogisticRegression(alpha=1e-10, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return LogisticRegression(C=1e10, **kwargs)


def fit_platt_calibrator(scores: np.ndarray, y: np.ndarray) -> PlattCalibrator:
    actual = np.asarray(y, dtype=np.int64).ravel()
    x = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
    if actual.size < 2 or len(np.unique(actual)) < 2:
        return PlattCalibrator(coef=1.0, intercept=0.0)
    model = _unpenalized_logistic_regression()
    model.fit(x, actual)
    return PlattCalibrator(coef=float(model.coef_[0, 0]), intercept=float(model.intercept_[0]))


def fit_score_isotonic(scores: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    actual = np.asarray(y, dtype=np.float64).ravel()
    x = np.asarray(scores, dtype=np.float64).ravel()
    model = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0.0, y_max=1.0)
    if actual.size < 2:
        model.fit(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        return model
    model.fit(x, actual)
    return model


@dataclass
class HorizonCalibrators:
    method: str
    per_horizon: tuple[Any, ...]


def fit_horizon_calibrators(
    horizons: tuple[int, ...],
    raw_calibration_matrix: np.ndarray,
    y_calibration_by_horizon: dict[int, np.ndarray],
    *,
    method: str,
) -> HorizonCalibrators:
    """Fit one calibrator per horizon on the calibration split."""

    calibrators: list[Any] = []
    for index, horizon in enumerate(horizons):
        scores = raw_calibration_matrix[:, index]
        y = y_calibration_by_horizon[int(horizon)]
        if method == "platt":
            calibrators.append(fit_platt_calibrator(scores, y))
        elif method == "isotonic":
            calibrators.append(fit_score_isotonic(scores, y))
        else:
            raise ValueError(f"unsupported horizon calibration method {method!r}")
    return HorizonCalibrators(method=method, per_horizon=tuple(calibrators))


def transform_horizon_scores(
    calibrators: HorizonCalibrators,
    raw_matrix: np.ndarray,
) -> np.ndarray:
    matrix = np.asarray(raw_matrix, dtype=np.float64)
    out = np.empty_like(matrix)
    for index, calibrator in enumerate(calibrators.per_horizon):
        scores = matrix[:, index]
        if isinstance(calibrator, PlattCalibrator):
            out[:, index] = calibrator.transform(scores)
        else:
            out[:, index] = calibrator.predict(scores)
    return np.clip(out, 0.0, 1.0)


def fit_hazard_platt_calibrator(hazard: np.ndarray, y_event: np.ndarray) -> PlattCalibrator:
    """Platt scaling on pooled step hazards (experiment 1.1.6-D5)."""

    h = np.clip(np.asarray(hazard, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    return fit_platt_calibrator(h, np.asarray(y_event, dtype=np.int64).ravel())


def calibrated_hazard_distribution(hazard: np.ndarray, calibrator: PlattCalibrator) -> dict[str, np.ndarray]:
    adjusted = np.clip(calibrator.transform(hazard), 0.0, 1.0)
    return hazard_to_distribution(adjusted)


def hazard_accumulation_max_error(hazard: np.ndarray) -> float:
    """Max |F(h) - (1 - S(h))| for a single hazard vector."""

    dist = hazard_to_distribution(np.clip(np.asarray(hazard, dtype=np.float64), 0.0, 1.0))
    cumulative = dist["cumulative"]
    survival = dist["survival"]
    rebuilt = 1.0 - survival
    return float(np.max(np.abs(cumulative - rebuilt))) if cumulative.size else 0.0