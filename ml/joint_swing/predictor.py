"""Unified Week 13 inference across classifier, magnitude, and duration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ml.joint_swing.adapters import (
    DurationTargetBundle,
    classification_from_row,
    load_duration_bundle,
    load_magnitude_model,
    predict_magnitude_quantiles,
)
from ml.joint_swing.config import (
    MAGNITUDE_TARGET,
    MODEL_VERSION,
    SCALES,
)
from ml.joint_swing.consistency import validate_joint_forecast
from ml.joint_swing.contracts import subset_quantiles
from ml.joint_swing.fusion import (
    fuse_event_probability,
    redistribute_structure_probabilities,
)
from ml.joint_swing.scenarios import (
    magnitude_to_target_price,
    select_primary_swing_family,
)
from ml.swing_classifier.predict import SwingClassifier
from ml.swing_duration.dataset import prepare_duration_dataset
from ml.structure_forecast.dataset import prepare_dataset


class JointSwingPredictor:
    def __init__(
        self,
        classifier: SwingClassifier,
        magnitude_root: Path,
        duration_root: Path,
        *,
        classifier_fusion_weight: float = 0.5,
    ) -> None:
        self.classifier = classifier
        self.magnitude_root = Path(magnitude_root)
        self.duration_root = Path(duration_root)
        self.classifier_fusion_weight = float(classifier_fusion_weight)
        self._duration_bundles: dict[str, DurationTargetBundle] = {}
        self._magnitude_models: dict[tuple[str, str], Any] = {}

    @classmethod
    def load(
        cls,
        *,
        classifier: str | Path,
        magnitude: str | Path,
        duration: str | Path,
        classifier_fusion_weight: float = 0.5,
    ) -> JointSwingPredictor:
        return cls(
            SwingClassifier.load(classifier),
            Path(magnitude),
            Path(duration),
            classifier_fusion_weight=classifier_fusion_weight,
        )

    def _duration_bundle(self, scale: str) -> DurationTargetBundle:
        if scale not in self._duration_bundles:
            self._duration_bundles[scale] = load_duration_bundle(
                self.duration_root,
                scale,
            )
        return self._duration_bundles[scale]

    def _magnitude_model(self, scale: str, side: str):
        key = (scale, side)
        if key not in self._magnitude_models:
            model_path = (
                self.magnitude_root / scale / side / MAGNITUDE_TARGET
            )
            self._magnitude_models[key] = load_magnitude_model(model_path)
        return self._magnitude_models[key]

    def predict_scale(
        self,
        candles: pd.DataFrame,
        scale: str,
        *,
        symbol: str = "BTCUSDT",
        timeframe: str = "15m",
    ) -> dict[str, Any]:
        if scale not in SCALES:
            raise ValueError(f"Unknown scale: {scale}")

        classifier_frame = self.classifier.predict(candles)
        scale_predictions = classifier_frame.loc[
            classifier_frame["scale"] == scale
        ]
        if scale_predictions.empty:
            raise ValueError(f"No classifier predictions for scale {scale}")

        classifier_row = scale_predictions.iloc[-1]
        classification = classification_from_row(classifier_row, scale)
        raw_probs = classification["raw_class_probabilities"]

        structure_datasets = prepare_dataset(candles, self.classifier)
        structure_frame = structure_datasets[scale]
        ready_rows = structure_frame.loc[structure_frame["ready"].astype(bool)]
        if ready_rows.empty:
            raise ValueError(f"No ready structure rows for scale {scale}")
        decision_row = ready_rows.iloc[-1]
        decision_frame = ready_rows.iloc[[-1]].copy()

        duration_frames = prepare_duration_dataset(
            candles,
            self.classifier,
        )
        duration_frame = duration_frames[scale]
        duration_ready = duration_frame.loc[
            duration_frame["duration_features_ready"].astype(bool)
        ]
        if duration_ready.empty:
            raise ValueError(
                f"No duration-ready rows for scale {scale}"
            )
        duration_row_frame = duration_ready.iloc[[-1]].copy()

        bundle = self._duration_bundle(scale)
        pivot_bars = bundle.pivot_predict(duration_row_frame)
        confirmation_bars = bundle.confirmation_predict(duration_row_frame)
        survival_event = bundle.survival_event_predict(duration_row_frame)

        classifier_event = (
            classification["probabilities"]["HIGH"]
            + classification["probabilities"]["LOW"]
        )
        fused_event = fuse_event_probability(
            classifier_event,
            survival_event,
            classifier_weight=self.classifier_fusion_weight,
        )
        fused_probs = redistribute_structure_probabilities(
            p_hh=raw_probs["HH"],
            p_hl=raw_probs["HL"],
            p_lh=raw_probs["LH"],
            p_ll=raw_probs["LL"],
            p_no_event=raw_probs["no_swing"],
            fused_event=fused_event,
        )
        probabilities = {
            "HIGH": fused_probs["HH"] + fused_probs["LH"],
            "LOW": fused_probs["HL"] + fused_probs["LL"],
            "NO_EVENT": fused_probs["NO_EVENT"],
        }

        primary_family = select_primary_swing_family(probabilities)
        side = "high" if primary_family == "HIGH" else "low"
        magnitude_model = self._magnitude_model(scale, side)
        magnitude_atr = predict_magnitude_quantiles(
            magnitude_model,
            decision_frame,
        )

        current_price = float(decision_row["decision_close"])
        atr = float(decision_row["decision_atr"])
        target_price = magnitude_to_target_price(
            current_price=current_price,
            atr=atr,
            magnitude_atr=magnitude_atr,
            swing_family=primary_family,
        )

        pivot_status = "future"
        if bool(decision_row.get("pivot_is_existing", False)):
            pivot_status = "existing"
        elif not bool(decision_row.get("pivot_is_future", True)):
            pivot_status = "unknown"

        forecast = {
            "symbol": symbol,
            "timeframe": timeframe,
            "scale": scale,
            "current_price": current_price,
            "atr": atr,
            "horizon_bars": SCALES[scale],
            "open_time_ms": int(classifier_row["open_time_ms"]),
            "probabilities": probabilities,
            "structure_probabilities": fused_probs,
            "primary_scenario": {
                "swing_family": primary_family,
                "pivot_status": pivot_status,
                "magnitude_atr": subset_quantiles(magnitude_atr),
                "target_price": subset_quantiles(target_price),
                "pivot_bars": subset_quantiles(pivot_bars),
                "confirmation_bars": subset_quantiles(confirmation_bars),
            },
            "alternates": {},
            "fusion": {
                "classifier_event_probability": classifier_event,
                "survival_event_probability": survival_event,
                "classifier_weight": self.classifier_fusion_weight,
                "fused_event_probability": fused_event,
            },
            "duration_manifest": bundle.manifest_entries,
            "structural_consistency": False,
            "joint_confidence": None,
            "model_version": MODEL_VERSION,
        }

        consistent, violations = validate_joint_forecast(forecast)
        forecast["structural_consistency"] = consistent
        if violations:
            forecast["consistency_violations"] = violations

        return forecast

    def predict_all_scales(
        self,
        candles: pd.DataFrame,
        *,
        symbol: str = "BTCUSDT",
        timeframe: str = "15m",
    ) -> dict[str, Any]:
        return {
            scale: self.predict_scale(
                candles,
                scale,
                symbol=symbol,
                timeframe=timeframe,
            )
            for scale in SCALES
        }

    def save_metadata(self, path: str | Path) -> None:
        payload = {
            "model_version": MODEL_VERSION,
            "classifier_fusion_weight": self.classifier_fusion_weight,
            "scales": SCALES,
            "classifier": str(self.classifier),
            "magnitude_root": str(self.magnitude_root),
            "duration_root": str(self.duration_root),
        }
        Path(path).write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )