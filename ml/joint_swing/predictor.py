"""Unified Week 13 inference across classifier, magnitude, and duration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd

from ml.joint_swing.adapters import (
    DurationTargetBundle,
    classification_from_row,
    load_duration_bundle,
    load_magnitude_model,
    magnitude_model_path,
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
from ml.joint_swing.progress import log as default_log
from ml.joint_swing.scenarios import (
    magnitude_to_target_price,
    select_primary_swing_family,
)
from ml.swing_classifier.predict import SwingClassifier
from ml.swing_duration.dataset import prepare_duration_dataset
from ml.structure_forecast.dataset import prepare_dataset

ProgressCallback = Callable[[str], None]


@dataclass
class InferenceContext:
    classifier_frame: pd.DataFrame
    structure_datasets: dict[str, pd.DataFrame]
    duration_frames: dict[str, pd.DataFrame]


class JointSwingPredictor:
    def __init__(
        self,
        classifier: SwingClassifier,
        magnitude_root: Path,
        duration_root: Path,
        *,
        classifier_fusion_weight: float = 0.5,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self.classifier = classifier
        self.magnitude_root = Path(magnitude_root)
        self.duration_root = Path(duration_root)
        self.classifier_fusion_weight = float(classifier_fusion_weight)
        self.on_progress = on_progress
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
        on_progress: ProgressCallback | None = None,
    ) -> JointSwingPredictor:
        emit = on_progress or default_log
        emit("Loading swing classifier ...")
        loaded = SwingClassifier.load(classifier)
        emit("Swing classifier ready")
        return cls(
            loaded,
            Path(magnitude),
            Path(duration),
            classifier_fusion_weight=classifier_fusion_weight,
            on_progress=on_progress,
        )

    def _emit(self, message: str) -> None:
        if self.on_progress:
            self.on_progress(message)

    def _duration_bundle(self, scale: str) -> DurationTargetBundle:
        if scale not in self._duration_bundles:
            self._emit(f"Loading duration models for {scale} ...")
            self._duration_bundles[scale] = load_duration_bundle(
                self.duration_root,
                scale,
            )
        return self._duration_bundles[scale]

    def _magnitude_model(self, scale: str, side: str):
        key = (scale, side)
        if key not in self._magnitude_models:
            self._emit(
                f"Loading magnitude model for {scale}/{side} ..."
            )
            model_path = magnitude_model_path(
                self.magnitude_root,
                scale,
                side,
            )
            self._magnitude_models[key] = load_magnitude_model(model_path)
        return self._magnitude_models[key]

    def build_inference_context(
        self,
        candles: pd.DataFrame,
    ) -> InferenceContext:
        n = len(candles)
        self._emit(
            f"[1/3] Week 10 classifier: scoring {n:,} candles "
            f"(all scales) ..."
        )
        classifier_frame = self.classifier.predict(candles)
        self._emit("[1/3] Classifier complete")

        self._emit(
            "[2/3] Week 11 structure dataset: features and labels ..."
        )
        structure_datasets = prepare_dataset(candles, self.classifier)
        self._emit("[2/3] Structure dataset complete")

        self._emit(
            "[3/3] Week 12 duration dataset: swing history features "
            "(micro, intermediate, major) ..."
        )
        duration_frames = prepare_duration_dataset(
            candles,
            self.classifier,
        )
        self._emit("[3/3] Duration dataset complete")

        return InferenceContext(
            classifier_frame=classifier_frame,
            structure_datasets=structure_datasets,
            duration_frames=duration_frames,
        )

    def _forecast_scale(
        self,
        context: InferenceContext,
        scale: str,
        *,
        symbol: str,
        timeframe: str,
    ) -> dict[str, Any]:
        if scale not in SCALES:
            raise ValueError(f"Unknown scale: {scale}")

        scale_predictions = context.classifier_frame.loc[
            context.classifier_frame["scale"] == scale
        ]
        if scale_predictions.empty:
            raise ValueError(f"No classifier predictions for scale {scale}")

        classifier_row = scale_predictions.iloc[-1]
        classification = classification_from_row(classifier_row, scale)
        raw_probs = classification["raw_class_probabilities"]

        structure_frame = context.structure_datasets[scale]
        ready_rows = structure_frame.loc[structure_frame["ready"].astype(bool)]
        if ready_rows.empty:
            raise ValueError(f"No ready structure rows for scale {scale}")
        decision_row = ready_rows.iloc[-1]
        decision_frame = ready_rows.iloc[[-1]].copy()

        duration_frame = context.duration_frames[scale]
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

    def predict_scale(
        self,
        candles: pd.DataFrame,
        scale: str,
        *,
        context: InferenceContext | None = None,
        symbol: str = "BTCUSDT",
        timeframe: str = "15m",
    ) -> dict[str, Any]:
        if context is None:
            self._emit(f"Building shared inference context for {scale} ...")
            context = self.build_inference_context(candles)
        return self._forecast_scale(
            context,
            scale,
            symbol=symbol,
            timeframe=timeframe,
        )

    def predict_scales(
        self,
        candles: pd.DataFrame,
        scales: Iterable[str],
        *,
        symbol: str = "BTCUSDT",
        timeframe: str = "15m",
    ) -> dict[str, dict[str, Any]]:
        scale_list = list(scales)
        if not scale_list:
            raise ValueError("No scales requested")

        self._emit(
            f"Shared feature pipeline for {len(candles):,} candles "
            f"→ {', '.join(scale_list)}"
        )
        context = self.build_inference_context(candles)
        results: dict[str, dict[str, Any]] = {}

        for index, scale in enumerate(scale_list, start=1):
            self._emit(
                f"Joint fusion [{index}/{len(scale_list)}]: {scale} ..."
            )
            results[scale] = self._forecast_scale(
                context,
                scale,
                symbol=symbol,
                timeframe=timeframe,
            )
            self._emit(f"Joint fusion [{index}/{len(scale_list)}]: {scale} done")

        return results

    def predict_all_scales(
        self,
        candles: pd.DataFrame,
        *,
        symbol: str = "BTCUSDT",
        timeframe: str = "15m",
    ) -> dict[str, Any]:
        return self.predict_scales(
            candles,
            SCALES,
            symbol=symbol,
            timeframe=timeframe,
        )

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