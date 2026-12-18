"""Platt and isotonic calibration for binary swing heads."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from ml.swing_classifier.multi_horizon.calibrate import fit_platt_calibrator, fit_score_isotonic

StagedCalibrationMethod = Literal["none", "platt", "isotonic"]


@dataclass(frozen=True)
class BinaryPlattCalibrator:
    coef: float
    intercept: float

    def transform(self, scores: np.ndarray) -> np.ndarray:
        z = self.coef * np.asarray(scores, dtype=np.float64) + self.intercept
        return np.clip(1.0 / (1.0 + np.exp(-z)), 0.0, 1.0)


@dataclass
class BinaryIsotonicCalibrator:
    x_min: float
    x_max: float
    x_thresholds: tuple[float, ...]
    y_thresholds: tuple[float, ...]

    def transform(self, scores: np.ndarray) -> np.ndarray:
        x = np.asarray(scores, dtype=np.float64).ravel()
        if not self.x_thresholds:
            return np.clip(x, 0.0, 1.0)
        xp = np.asarray(self.x_thresholds, dtype=np.float64)
        yp = np.asarray(self.y_thresholds, dtype=np.float64)
        clipped = np.clip(x, xp[0], xp[-1])
        return np.clip(np.interp(clipped, xp, yp), 0.0, 1.0)


def fit_binary_calibrator(
    scores: np.ndarray,
    y: np.ndarray,
    *,
    method: StagedCalibrationMethod,
) -> BinaryPlattCalibrator | BinaryIsotonicCalibrator | None:
    if method == "none":
        return None
    actual = np.asarray(y, dtype=np.int64).ravel()
    raw = np.asarray(scores, dtype=np.float64).ravel()
    if method == "platt":
        fitted = fit_platt_calibrator(raw, actual)
        return BinaryPlattCalibrator(coef=fitted.coef, intercept=fitted.intercept)
    if method == "isotonic":
        model = fit_score_isotonic(raw, actual)
        return BinaryIsotonicCalibrator(
            x_min=float(getattr(model, "X_min_", 0.0)),
            x_max=float(getattr(model, "X_max_", 1.0)),
            x_thresholds=tuple(float(v) for v in getattr(model, "X_thresholds_", [])),
            y_thresholds=tuple(float(v) for v in getattr(model, "y_thresholds_", [])),
        )
    raise ValueError(f"unsupported calibration method {method!r}")


def apply_binary_calibrator(
    scores: np.ndarray,
    calibrator: BinaryPlattCalibrator | BinaryIsotonicCalibrator | None,
) -> np.ndarray:
    if calibrator is None:
        return np.clip(np.asarray(scores, dtype=np.float64).reshape(-1), 0.0, 1.0)
    return calibrator.transform(scores)


def calibrator_to_dict(calibrator: Any | None) -> dict[str, Any] | None:
    if calibrator is None:
        return None
    payload = asdict(calibrator)
    payload["type"] = type(calibrator).__name__
    return payload


def calibrator_from_dict(payload: dict[str, Any] | None) -> BinaryPlattCalibrator | BinaryIsotonicCalibrator | None:
    if not payload:
        return None
    kind = payload.get("type")
    if kind == "BinaryPlattCalibrator":
        return BinaryPlattCalibrator(coef=float(payload["coef"]), intercept=float(payload["intercept"]))
    if kind == "BinaryIsotonicCalibrator":
        return BinaryIsotonicCalibrator(
            x_min=float(payload["x_min"]),
            x_max=float(payload["x_max"]),
            x_thresholds=tuple(float(v) for v in payload.get("x_thresholds") or ()),
            y_thresholds=tuple(float(v) for v in payload.get("y_thresholds") or ()),
        )
    raise ValueError(f"unknown calibrator type {kind!r}")