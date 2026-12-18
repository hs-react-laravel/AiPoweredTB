"""Learn future vs existing pivot mass from causal structure features."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.joint_swing.structure_intelligence import pivot_timing_probabilities


def pivot_label_from_row(row: pd.Series) -> float | None:
    if not bool(row.get("pivot_is_future", False)):
        if bool(row.get("pivot_is_existing", False)):
            return 1.0
        return None
    return 0.0


def feature_vector(row: pd.Series) -> np.ndarray:
    return np.array(
        [
            float(row.get("has_swing", 0.0)),
            float(row.get("bars_since_swing", 0.0)),
            float(row.get("last_direction", 0.0)),
        ],
        dtype=float,
    )


class PivotTimingClassifier:
    """Logistic model: P(existing pivot | causal structure)."""

    def __init__(self) -> None:
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.training_info: dict = {}

    def fit(self, frame: pd.DataFrame) -> PivotTimingClassifier:
        train = frame.loc[
            frame["partition"].isin(("train", "validation", "calibration"))
            & frame["realized_family"].isin(("HIGH", "LOW"))
        ]
        features = []
        labels = []
        for _, row in train.iterrows():
            label = pivot_label_from_row(row)
            if label is None:
                continue
            vec = feature_vector(row)
            if not np.isfinite(vec).all():
                continue
            features.append(vec)
            labels.append(label)

        if len(labels) < 50:
            self.weights = None
            self.training_info = {
                "supported": False,
                "samples": len(labels),
            }
            return self

        x = np.vstack(features)
        y = np.asarray(labels, dtype=float)
        weights = np.zeros(x.shape[1], dtype=float)
        bias = 0.0
        for _ in range(30):
            z = x @ weights + bias
            pred = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            error = pred - y
            grad_w = x.T @ error / len(y) + 0.02 * weights
            grad_b = float(np.mean(error))
            h = pred * (1.0 - pred)
            xhx = (x * h[:, None]).T @ x / len(y) + 0.02 * np.eye(x.shape[1])
            try:
                step = np.linalg.solve(xhx, grad_w)
            except np.linalg.LinAlgError:
                break
            weights -= step
            bias -= grad_b

        self.weights = weights
        self.bias = bias
        calibrated = self.predict_proba(x)
        baseline = float(np.mean(y))
        baseline_brier = float(np.mean((baseline - y) ** 2))
        model_brier = float(np.mean((calibrated - y) ** 2))
        self.training_info = {
            "supported": True,
            "samples": int(len(y)),
            "positive_rate": baseline,
            "brier_score": model_brier,
            "constant_baseline_brier": baseline_brier,
            "skill_vs_constant": 1.0 - model_brier / max(baseline_brier, 1e-12),
        }
        return self

    def predict_proba_existing(self, row: pd.Series) -> float | None:
        if self.weights is None:
            return None
        vec = feature_vector(row).reshape(1, -1)
        z = vec @ self.weights + self.bias
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))))

    def pivot_timing(
        self,
        structure_row: pd.Series,
        *,
        primary_outcome: str,
        event_probability: float,
    ) -> dict[str, float]:
        existing_share = self.predict_proba_existing(structure_row)
        if existing_share is None:
            return pivot_timing_probabilities(
                structure_row,
                primary_outcome=primary_outcome,
                event_probability=event_probability,
            )

        event_probability = float(min(1.0, max(0.0, event_probability)))
        if primary_outcome == "NO_EVENT":
            return {"future": 0.0, "existing": 0.0, "none": 1.0}

        existing = event_probability * existing_share
        future = event_probability - existing
        return {
            "future": float(max(0.0, future)),
            "existing": float(max(0.0, existing)),
            "none": float(1.0 - event_probability),
        }

    def save(self, path: Path) -> None:
        payload = {
            "weights": self.weights.tolist() if self.weights is not None else None,
            "bias": self.bias,
            "training_info": self.training_info,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> PivotTimingClassifier:
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = cls()
        weights = payload.get("weights")
        model.weights = (
            np.asarray(weights, dtype=float) if weights is not None else None
        )
        model.bias = float(payload.get("bias", 0.0))
        model.training_info = payload.get("training_info", {})
        return model