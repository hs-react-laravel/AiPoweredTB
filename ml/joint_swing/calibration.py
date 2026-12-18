"""Joint confidence calibration from OOF rows."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ml.joint_swing.fusion import fuse_event_probability, redistribute_swing_probabilities
from ml.joint_swing.labels import joint_success_row


def _entropy(probs: np.ndarray) -> float:
    values = probs[probs > 0]
    if values.size == 0:
        return 0.0
    return float(-np.sum(values * np.log(values)))


def feature_vector(row: pd.Series, classifier_weight: float) -> np.ndarray:
    probs = np.array(
        [
            row["p_HH"],
            row["p_HL"],
            row["p_LH"],
            row["p_LL"],
            row["p_no_swing"],
        ],
        dtype=float,
    )
    clf_event = float(row["classifier_event_probability"])
    surv_event = float(row["survival_event_probability"])
    fused_event = fuse_event_probability(
        clf_event,
        surv_event,
        classifier_weight=classifier_weight,
    )
    width_high = float(row["pred_delta_q90_high"] - row["pred_delta_q10_high"])
    width_low = float(row["pred_delta_q90_low"] - row["pred_delta_q10_low"])
    pivot_width = float(row["pred_pivot_q90"] - row["pred_pivot_q10"])
    return np.array(
        [
            fused_event,
            clf_event - surv_event,
            _entropy(probs),
            width_high,
            width_low,
            pivot_width,
        ],
        dtype=float,
    )


class JointConfidenceModel:
    def __init__(self) -> None:
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.training_info: dict = {}

    def fit(
        self,
        frame: pd.DataFrame,
        *,
        classifier_weight: float,
    ) -> JointConfidenceModel:
        train = frame.loc[frame["partition"].isin(("calibration", "validation"))]
        if len(train) < 50:
            train = frame

        rows_x = []
        rows_y = []
        for _, row in train.iterrows():
            realized = str(row["realized_family"])
            p_high = float(row["p_HH"] + row["p_LH"])
            p_low = float(row["p_HL"] + row["p_LL"])
            families = redistribute_swing_probabilities(
                p_high=p_high,
                p_low=p_low,
                p_no_event=float(row["p_no_swing"]),
                fused_event=fuse_event_probability(
                    float(row["classifier_event_probability"]),
                    float(row["survival_event_probability"]),
                    classifier_weight=classifier_weight,
                ),
            )
            predicted = max(("HIGH", "LOW", "NO_EVENT"), key=lambda k: families[k])
            if predicted == "HIGH":
                pred_delta_q10 = row["pred_delta_q10_high"]
                pred_delta_q90 = row["pred_delta_q90_high"]
            elif predicted == "LOW":
                pred_delta_q10 = row["pred_delta_q10_low"]
                pred_delta_q90 = row["pred_delta_q90_low"]
            else:
                pred_delta_q10 = np.nan
                pred_delta_q90 = np.nan

            success = joint_success_row(
                realized_family=realized,
                predicted_family=predicted,
                realized_price_delta_atr=float(
                    row.get("realized_price_delta_atr", np.nan)
                ),
                pred_price_delta_q10=float(pred_delta_q10),
                pred_price_delta_q90=float(pred_delta_q90),
                realized_pivot_bars=float(row.get("realized_pivot_bars", np.nan)),
                pred_pivot_q10=float(row["pred_pivot_q10"]),
                pred_pivot_q90=float(row["pred_pivot_q90"]),
            )
            rows_x.append(feature_vector(row, classifier_weight))
            rows_y.append(1.0 if success else 0.0)

        x = np.vstack(rows_x)
        y = np.asarray(rows_y, dtype=float)

        # Logistic regression via Newton steps (small feature dimension).
        weights = np.zeros(x.shape[1], dtype=float)
        bias = 0.0
        for _ in range(25):
            z = x @ weights + bias
            pred = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            error = pred - y
            grad_w = x.T @ error / len(y) + 0.01 * weights
            grad_b = float(np.mean(error))
            h = pred * (1.0 - pred)
            xhx = (x * h[:, None]).T @ x / len(y) + 0.01 * np.eye(x.shape[1])
            try:
                step = np.linalg.solve(xhx, grad_w)
            except np.linalg.LinAlgError:
                break
            weights -= step
            bias -= grad_b

        self.weights = weights
        self.bias = bias
        calibrated = self.predict_proba(x)
        constant = float(np.mean(y))
        constant_brier = float(np.mean((constant - y) ** 2))
        model_brier = float(np.mean((calibrated - y) ** 2))
        self.training_info = {
            "samples": int(len(y)),
            "positive_rate": constant,
            "brier_score": model_brier,
            "constant_baseline_brier": constant_brier,
            "skill_vs_constant": 1.0 - model_brier / max(constant_brier, 1e-12),
        }
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("JointConfidenceModel is not fitted")
        z = features @ self.weights + self.bias
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def predict_row(self, row: pd.Series, classifier_weight: float) -> float:
        features = feature_vector(row, classifier_weight).reshape(1, -1)
        return float(self.predict_proba(features)[0])

    def save(self, path: Path) -> None:
        if self.weights is None:
            raise RuntimeError("JointConfidenceModel is not fitted")
        payload = {
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "training_info": self.training_info,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> JointConfidenceModel:
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = cls()
        model.weights = np.asarray(payload["weights"], dtype=float)
        model.bias = float(payload["bias"])
        model.training_info = payload.get("training_info", {})
        return model