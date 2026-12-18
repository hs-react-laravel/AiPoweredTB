"""Unified 1.2.0 prediction contract on top of ``SwingClassifier``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ml.swing_classifier.calibrate import CLASSES, NAMED_RELATIONS
from ml.swing_classifier.predict import SwingClassifier
from ml.swing_classifier.production.confidence import (
    ConfidencePolicy,
    apply_confidence_policy,
    conditional_direction_given_swing,
    conditional_relation_probabilities,
    family_swing_probabilities,
    named_event_probability,
)
from ml.swing_classifier.production.config import RELEASE_VERSION, load_release_spec


class ProductionSwingClassifier:
    """Loads a ``releases/1.2.0`` bundle and emits standardized prediction records."""

    def __init__(
        self,
        classifier: SwingClassifier,
        *,
        manifest: dict[str, Any],
        confidence: ConfidencePolicy | None = None,
    ) -> None:
        self.classifier = classifier
        self.manifest = manifest
        self.confidence = confidence or ConfidencePolicy()
        self.model_version = str(manifest.get("model_version", RELEASE_VERSION))

    @classmethod
    def load(cls, directory: str | Path, *, confidence: ConfidencePolicy | None = None) -> ProductionSwingClassifier:
        path = Path(directory)
        manifest_path = path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        if not manifest and (path / "swing.json").is_file():
            swing_payload = json.loads((path / "swing.json").read_text(encoding="utf-8"))
            manifest = swing_payload.get("release_manifest") or {}
        classifier = SwingClassifier.load(path)
        return cls(classifier, manifest=manifest, confidence=confidence)

    @classmethod
    def load_current(cls, *, confidence: ConfidencePolicy | None = None) -> ProductionSwingClassifier:
        from ml.swing_classifier.production.config import current_pointer_path

        pointer = current_pointer_path()
        payload = json.loads(pointer.read_text(encoding="utf-8"))
        return cls.load(payload["release_path"], confidence=confidence)

    def predict_frame(self, candles: pd.DataFrame) -> pd.DataFrame:
        return self.classifier.predict(candles)

    def predict_records(
        self,
        candles: pd.DataFrame,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
    ) -> list[dict[str, Any]]:
        frame = self.predict_frame(candles)
        policy = self.confidence
        try:
            spec = load_release_spec()
            cp = spec.get("confidence_policy") or {}
            if cp:
                policy = ConfidencePolicy(
                    min_event_probability=float(cp.get("min_event_probability", policy.min_event_probability)),
                    max_no_swing_probability=float(cp.get("max_no_swing_probability", policy.max_no_swing_probability)),
                    min_relation_probability=float(cp.get("min_relation_probability", policy.min_relation_probability)),
                )
        except FileNotFoundError:
            pass
        records: list[dict[str, Any]] = []
        for _, row in frame.iterrows():
            if not bool(row.get("predict_bar", False)):
                continue
            scale_manifest = (self.manifest.get("scales") or {}).get(str(row["scale"]), {})
            records.append(
                format_prediction_record(
                    row,
                    model_version=self.model_version,
                    symbol=symbol,
                    timeframe=timeframe,
                    scale_manifest=scale_manifest,
                    policy=policy,
                )
            )
        return records


def format_prediction_record(
    row: pd.Series | dict,
    *,
    model_version: str,
    symbol: str | None,
    timeframe: str | None,
    scale_manifest: dict[str, Any],
    policy: ConfidencePolicy,
) -> dict[str, Any]:
    series = row if isinstance(row, pd.Series) else pd.Series(row)
    probabilities = {name: float(series.get(f"p_{name}", np.nan)) for name in CLASSES}
    if not all(np.isfinite(value) for value in probabilities.values()):
        return {
            "model_version": model_version,
            "symbol": symbol,
            "timeframe": timeframe,
            "scale": str(series["scale"]),
            "decision_bar": int(series.get("bar_index", -1)) if "bar_index" in series.index else None,
            "status": "not_ready",
        }

    p_event = named_event_probability(probabilities)
    family_probs = family_swing_probabilities(probabilities)
    p_high_given_swing = conditional_direction_given_swing(probabilities)
    conditional = conditional_relation_probabilities(probabilities)
    decision, status, confidence = apply_confidence_policy(probabilities, policy=policy)
    mh = scale_manifest.get("multi_horizon") or {"enabled": False}
    architecture = scale_manifest.get("architecture", "multiclass")
    source = scale_manifest.get("source_experiment")

    return {
        "model_version": model_version,
        "symbol": symbol,
        "timeframe": timeframe,
        "scale": str(series["scale"]),
        "decision_bar": int(series["bar_index"]) if "bar_index" in series.index else None,
        "open_time_ms": int(series["open_time_ms"]),
        "available_at_ms": int(series["available_at_ms"]) if pd.notna(series.get("available_at_ms")) else None,
        "prediction_event": bool(series.get("prediction_event")),
        "event_type": "swing_confirmed" if p_event >= 0.5 else "no_swing_within_horizon",
        "last_relation": str(series.get("last_relation", "")),
        "horizon": int(series["horizon"]),
        "architecture": architecture,
        "source_model": source,
        "probabilities": probabilities,
        "family_probabilities": family_probs,
        "event_probability": p_event,
        "direction_high_given_swing": p_high_given_swing,
        "conditional_probabilities": conditional,
        "multi_horizon": mh,
        "decision": decision,
        "confidence": confidence,
        "status": status,
    }


def decompose_test_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Split saved experiment scale metrics into event, relation and combined blocks."""

    scales_out: dict[str, Any] = {}
    for scale in report.get("scales") or []:
        name = scale.get("name")
        test = scale.get("test") or {}
        hm = scale.get("hierarchical_metrics") or {}
        scales_out[name] = {
            "combined": {
                "log_loss": test.get("log_loss"),
                "skill": test.get("skill"),
                "balanced_accuracy": test.get("balanced_accuracy"),
                "macro_f1": test.get("macro_f1"),
            },
            "event": {
                "log_loss": hm.get("event_log_loss"),
                "skill": hm.get("event_skill"),
                "pr_auc": hm.get("no_sw_pr_auc"),
                "ece": hm.get("event_ece"),
            },
            "relation": {
                "balanced_accuracy": hm.get("relation_bal_acc"),
                "combined_log_loss": hm.get("combined_log_loss"),
            },
        }
    return scales_out