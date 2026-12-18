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
    validate_duration_deployment,
)
from ml.joint_swing.artifacts import load_scale_artifacts
from ml.joint_swing.config import (
    MAGNITUDE_TARGET,
    MODEL_VERSION,
    SCALES,
)
from ml.joint_swing.dependency import adjust_duration_quantiles
from ml.joint_swing.consistency import validate_joint_forecast
from ml.joint_swing.contracts import subset_quantiles
from ml.joint_swing.fusion import (
    fuse_event_probability,
    redistribute_structure_probabilities,
)
from ml.joint_swing.progress import log as default_log
from ml.joint_swing.inference import (
    align_decision_rows,
    infer_pivot_status_causal,
    timestamp_metadata,
)
from ml.joint_swing.scenarios import (
    signed_price_delta_to_target_price,
)
from ml.joint_swing.structure_intelligence import (
    confirmed_structural_levels,
    enrich_confirmed_levels,
    family_probabilities_from_structure,
    pivot_timing_probabilities,
    reconcile_structure_probabilities,
    select_primary_outcome,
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
        joint_model: Path | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self.classifier = classifier
        self.magnitude_root = Path(magnitude_root)
        self.duration_root = Path(duration_root)
        self.joint_model = Path(joint_model) if joint_model else None
        self.classifier_fusion_weight = float(classifier_fusion_weight)
        self.on_progress = on_progress
        self._duration_bundles: dict[str, DurationTargetBundle] = {}
        self._magnitude_models: dict[tuple[str, str], Any] = {}
        self._joint_artifacts: dict[str, dict[str, Any]] = {}

    @classmethod
    def load(
        cls,
        *,
        classifier: str | Path,
        magnitude: str | Path,
        duration: str | Path,
        classifier_fusion_weight: float = 0.5,
        joint_model: Path | None = None,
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
            joint_model=joint_model,
            on_progress=on_progress,
        )

    def _emit(self, message: str) -> None:
        if self.on_progress:
            self.on_progress(message)

    def _scale_joint_artifacts(self, scale: str) -> dict[str, Any]:
        if scale not in self._joint_artifacts:
            if self.joint_model is not None and self.joint_model.is_dir():
                self._joint_artifacts[scale] = load_scale_artifacts(
                    self.joint_model,
                    scale,
                )
            else:
                self._joint_artifacts[scale] = {
                    "classifier_weight": self.classifier_fusion_weight,
                    "dependency": {"supported": False},
                    "confidence": None,
                    "pivot_classifier": None,
                }
        return self._joint_artifacts[scale]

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
        candles: pd.DataFrame,
        context: InferenceContext,
        scale: str,
        *,
        symbol: str,
        timeframe: str,
        research_mode: bool = False,
        bar_index: int | None = None,
    ) -> dict[str, Any]:
        if scale not in SCALES:
            raise ValueError(f"Unknown scale: {scale}")

        structure_frame = context.structure_datasets[scale]
        duration_frame = context.duration_frames[scale]
        aligned = align_decision_rows(
            candles=candles,
            classifier_frame=context.classifier_frame,
            structure_frame=structure_frame,
            duration_frame=duration_frame,
            scale=scale,
            bar_index=bar_index,
        )

        classification = classification_from_row(aligned.classifier_row, scale)
        raw_probs = classification["raw_class_probabilities"]
        decision_row = aligned.structure_row
        decision_frame = aligned.structure_row.to_frame().T.copy()
        duration_row_frame = aligned.duration_row.to_frame().T.copy()

        joint_artifacts = self._scale_joint_artifacts(scale)
        fusion_weight = float(
            joint_artifacts.get("classifier_weight", self.classifier_fusion_weight)
        )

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
            classifier_weight=fusion_weight,
        )
        fused_probs = redistribute_structure_probabilities(
            p_hh=raw_probs["HH"],
            p_hl=raw_probs["HL"],
            p_lh=raw_probs["LH"],
            p_ll=raw_probs["LL"],
            p_no_event=raw_probs["no_swing"],
            fused_event=fused_event,
        )

        current_price = float(decision_row["decision_close"])
        atr = float(decision_row["decision_atr"])

        high_delta = predict_magnitude_quantiles(
            self._magnitude_model(scale, "high"),
            decision_frame,
        )
        low_delta = predict_magnitude_quantiles(
            self._magnitude_model(scale, "low"),
            decision_frame,
        )
        dependency = joint_artifacts.get("dependency", {"supported": False})
        if dependency.get("supported"):
            magnitude_for_pivot = max(
                high_delta.get("q50", 0.0),
                abs(low_delta.get("q50", 0.0)),
            )
            pivot_bars = adjust_duration_quantiles(
                pivot_bars,
                magnitude_atr=float(magnitude_for_pivot),
                dependency=dependency,
            )
        target_price_high = signed_price_delta_to_target_price(
            current_price=current_price,
            atr=atr,
            price_delta_atr=high_delta,
        )
        target_price_low = signed_price_delta_to_target_price(
            current_price=current_price,
            atr=atr,
            price_delta_atr=low_delta,
        )

        levels = confirmed_structural_levels(
            decision_row,
            current_price=current_price,
            atr=atr,
        )
        levels = enrich_confirmed_levels(
            levels,
            candles,
            self.classifier,
            scale,
            aligned.bar_index,
        )

        structure_probs = reconcile_structure_probabilities(
            fused_probs,
            target_price_high=target_price_high,
            target_price_low=target_price_low,
            levels=levels,
        )
        probabilities = family_probabilities_from_structure(structure_probs)

        primary_outcome = select_primary_outcome(probabilities)
        pivot_model = joint_artifacts.get("pivot_classifier")
        if pivot_model is not None:
            pivot_timing = pivot_model.pivot_timing(
                decision_row,
                primary_outcome=primary_outcome,
                event_probability=fused_event,
            )
        else:
            pivot_timing = pivot_timing_probabilities(
                decision_row,
                primary_outcome=primary_outcome,
                event_probability=fused_event,
            )
        pivot_status = infer_pivot_status_causal(decision_row)

        if primary_outcome == "HIGH":
            primary_scenario = {
                "outcome": "HIGH",
                "swing_family": "HIGH",
                "pivot_status": pivot_status,
                "price_delta_atr": subset_quantiles(high_delta),
                "target_price": subset_quantiles(target_price_high),
                "pivot_bars": subset_quantiles(pivot_bars),
                "confirmation_bars": subset_quantiles(confirmation_bars),
                "pivot_timing": pivot_timing,
            }
        elif primary_outcome == "LOW":
            primary_scenario = {
                "outcome": "LOW",
                "swing_family": "LOW",
                "pivot_status": pivot_status,
                "price_delta_atr": subset_quantiles(low_delta),
                "target_price": subset_quantiles(target_price_low),
                "pivot_bars": subset_quantiles(pivot_bars),
                "confirmation_bars": subset_quantiles(confirmation_bars),
                "pivot_timing": pivot_timing,
            }
        else:
            primary_scenario = {
                "outcome": "NO_EVENT",
                "swing_family": None,
                "pivot_status": pivot_status,
                "pivot_timing": pivot_timing,
            }

        alternates = {
            "HIGH": {
                "target_price": subset_quantiles(target_price_high),
                "price_delta_atr": subset_quantiles(high_delta),
            },
            "LOW": {
                "target_price": subset_quantiles(target_price_low),
                "price_delta_atr": subset_quantiles(low_delta),
            },
        }

        forecast = {
            "symbol": symbol,
            "timeframe": timeframe,
            "scale": scale,
            "current_price": current_price,
            "atr": atr,
            "horizon_bars": SCALES[scale],
            "research_mode": research_mode,
            "timestamps": timestamp_metadata(aligned),
            "confirmed_levels": levels,
            "probabilities": probabilities,
            "structure_probabilities": structure_probs,
            "structure_probabilities_pre_reconcile": fused_probs,
            "primary_scenario": primary_scenario,
            "alternates": alternates,
            "fusion": {
                "classifier_event_probability": classifier_event,
                "survival_event_probability": survival_event,
                "classifier_weight": fusion_weight,
                "fused_event_probability": fused_event,
            },
            "duration_manifest": bundle.manifest_entries,
            "structural_consistency": False,
            "joint_confidence": None,
            "model_version": MODEL_VERSION,
            "magnitude_duration_dependency": dependency,
        }

        confidence_model = joint_artifacts.get("confidence")
        if confidence_model is not None:
            confidence_row = pd.Series(
                {
                    **{f"p_{key}": raw_probs[key] for key in raw_probs},
                    "classifier_event_probability": classifier_event,
                    "survival_event_probability": survival_event,
                    "pred_delta_q10_high": high_delta["q10"],
                    "pred_delta_q90_high": high_delta["q90"],
                    "pred_delta_q10_low": low_delta["q10"],
                    "pred_delta_q90_low": low_delta["q90"],
                    "pred_pivot_q10": pivot_bars["q10"],
                    "pred_pivot_q90": pivot_bars["q90"],
                }
            )
            forecast["joint_confidence"] = confidence_model.predict_row(
                confidence_row,
                fusion_weight,
            )

        consistent, violations = validate_joint_forecast(forecast)
        forecast["structural_consistency"] = consistent
        if violations:
            forecast["consistency_violations"] = violations

        return forecast

    def forecast_at_bar(
        self,
        candles: pd.DataFrame,
        context: InferenceContext,
        scale: str,
        *,
        bar_index: int,
        symbol: str = "BTCUSDT",
        timeframe: str = "15m",
        research_mode: bool = False,
    ) -> dict[str, Any]:
        return self._forecast_scale(
            candles,
            context,
            scale,
            symbol=symbol,
            timeframe=timeframe,
            research_mode=research_mode,
            bar_index=bar_index,
        )

    def predict_scale(
        self,
        candles: pd.DataFrame,
        scale: str,
        *,
        context: InferenceContext | None = None,
        symbol: str = "BTCUSDT",
        timeframe: str = "15m",
        research_mode: bool = False,
    ) -> dict[str, Any]:
        if context is None:
            self._emit(f"Building shared inference context for {scale} ...")
            context = self.build_inference_context(candles)
        return self._forecast_scale(
            candles,
            context,
            scale,
            symbol=symbol,
            timeframe=timeframe,
            research_mode=research_mode,
        )

    def predict_scales(
        self,
        candles: pd.DataFrame,
        scales: Iterable[str],
        *,
        symbol: str = "BTCUSDT",
        timeframe: str = "15m",
        research_mode: bool = False,
    ) -> dict[str, dict[str, Any]]:
        scale_list = list(scales)
        if not scale_list:
            raise ValueError("No scales requested")

        if not research_mode:
            validate_duration_deployment(
                self.duration_root,
                scale_list,
                research=False,
            )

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
                candles,
                context,
                scale,
                symbol=symbol,
                timeframe=timeframe,
                research_mode=research_mode,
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