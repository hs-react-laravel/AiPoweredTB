"""Load Week 10–12 models and normalize their outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ml.joint_swing.config import MAGNITUDE_TARGET, SCALES
from ml.joint_swing.contracts import (
    quantile_dict_from_array,
    structure_probabilities,
    swing_family_probabilities,
    subset_quantiles,
)
from ml.swing_classifier.calibrate import CLASSES
from ml.swing_magnitude.model import QuantileModel
from ml.structure_forecast.dataset import feature_matrix

PROB_COLUMNS = tuple(f"p_{name}" for name in CLASSES)
MAGNITUDE_SIDES = ("high", "low")
DURATION_TARGETS = ("pivot", "confirmation", "survival")


def classification_from_row(row: pd.Series, scale: str) -> dict[str, Any]:
    """Build JSI inputs from calibrated ``p_*`` columns only (never threshold-gated labels)."""
    probs = {name: float(row[f"p_{name}"]) for name in CLASSES}
    return {
        "scale": scale,
        "probabilities": swing_family_probabilities(
            probs["HH"],
            probs["HL"],
            probs["LH"],
            probs["LL"],
            probs["no_swing"],
        ),
        "structure_probabilities": structure_probabilities(
            probs["HH"],
            probs["HL"],
            probs["LH"],
            probs["LL"],
            probs["no_swing"],
        ),
        "raw_class_probabilities": probs,
        "last_direction": float(row["last_direction"]),
        "last_relation": row.get("last_relation"),
        "open_time_ms": int(row["open_time_ms"]),
        "available_at_ms": (
            int(row["available_at_ms"])
            if "available_at_ms" in row.index and pd.notna(row["available_at_ms"])
            else None
        ),
    }


def magnitude_model_path(
    magnitude_root: Path,
    scale: str,
    side: str,
    *,
    target: str = MAGNITUDE_TARGET,
) -> Path:
    return magnitude_root / scale / side / target


def magnitude_model_ready(
    magnitude_root: Path,
    scale: str,
    side: str,
    *,
    target: str = MAGNITUDE_TARGET,
) -> bool:
    path = magnitude_model_path(magnitude_root, scale, side, target=target)
    return (path / "metadata.json").is_file()


def trained_magnitude_scales(magnitude_root: Path) -> set[str]:
    report_path = magnitude_root / "magnitude_report.json"
    if report_path.is_file():
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        return {str(name) for name in payload}

    scales: set[str] = set()
    if not magnitude_root.is_dir():
        return scales

    for child in magnitude_root.iterdir():
        if not child.is_dir():
            continue
        if magnitude_model_ready(magnitude_root, child.name, "high") and magnitude_model_ready(
            magnitude_root, child.name, "low"
        ):
            scales.add(child.name)
    return scales


def missing_magnitude_artifacts(
    magnitude_root: Path,
    scales: Iterable[str],
    *,
    target: str = MAGNITUDE_TARGET,
) -> list[str]:
    missing: list[str] = []
    for scale in scales:
        for side in MAGNITUDE_SIDES:
            rel = magnitude_model_path(
                magnitude_root,
                scale,
                side,
                target=target,
            )
            if not (rel / "metadata.json").is_file():
                missing.append(str(rel / "metadata.json"))
    return missing


def validate_magnitude_for_scales(
    magnitude_root: Path,
    scales: Iterable[str],
) -> None:
    scale_list = list(scales)
    missing = missing_magnitude_artifacts(magnitude_root, scale_list)
    if not missing:
        return

    trained = sorted(trained_magnitude_scales(magnitude_root))
    lines = [
        "Swing magnitude models are missing for this predict run.",
        f"Magnitude root: {magnitude_root}",
        "Missing files:",
        *[f"  - {path}" for path in missing],
    ]
    if trained:
        lines.append(
            f"Trained scales in magnitude_report: {', '.join(trained)}"
        )
        lines.append(
            "Use --scale with a trained scale, e.g. --scale major, "
            "or retrain magnitude with --scale all."
        )
    else:
        lines.append(
            "No magnitude_report.json or quantile models found. "
            "Run: python -m ml.swing_magnitude.train --scale all"
        )
    raise FileNotFoundError("\n".join(lines))


def validate_duration_deployment(
    duration_root: Path,
    scales: Iterable[str],
    *,
    research: bool,
) -> dict[str, Any]:
    """
    Enforce Week 12 deployment approval unless --research is set.
    """

    manifest_path = duration_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing duration manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "research_mode": research,
        "duration_root": str(duration_root),
        "scales": {},
        "deployment_approved": True,
    }

    blocked: list[str] = []
    for scale in scales:
        scale_info = manifest.get("models", {}).get(scale, {})
        scale_report: dict[str, Any] = {}
        for target in DURATION_TARGETS:
            entry = scale_info.get(target, {})
            approved = bool(entry.get("deployment_approved", False))
            selected = entry.get("selected", "missing")
            scale_report[target] = {
                "selected": selected,
                "deployment_approved": approved,
            }
            if not research and not approved:
                blocked.append(f"{scale}/{target} (selected={selected})")
        report["scales"][scale] = scale_report

    if blocked:
        report["deployment_approved"] = False
        lines = [
            "Duration models are not approved for deployment.",
            "Blocked:",
            *[f"  - {item}" for item in blocked],
            "Re-run with --research to allow baseline/abstain inference, "
            "or promote Week 12 models in swing_duration.train "
            "(omit --development, pass acceptance gates).",
        ]
        raise PermissionError("\n".join(lines))

    if research:
        report["note"] = (
            "Research mode: unapproved duration models and baselines allowed."
        )

    return report


def load_magnitude_model(path: Path) -> QuantileModel:
    if not (path / "metadata.json").is_file():
        raise FileNotFoundError(
            f"Magnitude model not found at {path} "
            f"(expected metadata.json and q*.txt boosters)"
        )
    return QuantileModel.load(path)


def predict_magnitude_quantiles(
    model: QuantileModel,
    frame: pd.DataFrame,
) -> dict[str, float]:
    matrix = feature_matrix(frame)
    values = model.predict(matrix, calibrated=True)
    if len(values) != 1:
        raise ValueError("Expected a single-row magnitude prediction")
    return quantile_dict_from_array(values[0])


def survival_event_probability(hazards: np.ndarray) -> float:
    hazards = np.asarray(hazards, dtype=float).reshape(-1)
    if hazards.size == 0:
        raise ValueError("Empty hazard vector")
    survival = 1.0
    for hazard in hazards:
        survival *= 1.0 - hazard
    return float(1.0 - survival)


class DurationTargetBundle:
    """Resolved pivot / confirmation / survival predictors for one scale."""

    def __init__(
        self,
        *,
        pivot_predict,
        confirmation_predict,
        survival_event_predict,
        manifest_entries: dict[str, dict],
    ) -> None:
        self.pivot_predict = pivot_predict
        self.confirmation_predict = confirmation_predict
        self.survival_event_predict = survival_event_predict
        self.manifest_entries = manifest_entries


def _load_quantile_bundle(
    target_dir: Path,
    entry: dict,
    target_name: str,
):
    from ml.swing_duration.baseline import DurationBaseline
    from ml.swing_duration.quantile import DurationQuantileModel
    from ml.swing_duration.quantile_calibration import DurationQuantileCalibrator

    selected = entry.get("selected", "abstain")
    artifacts = list(entry.get("artifacts", []))

    baseline_path = target_dir / "baseline.json"
    if selected == "abstain" or not artifacts:
        if not baseline_path.is_file():
            raise FileNotFoundError(
                f"No duration model for {target_name} in {target_dir}"
            )
        baseline = DurationBaseline.load(baseline_path)

        def predict(frame):
            values, _ = baseline.predict_frame(frame)
            return quantile_dict_from_array(values[0])

        return predict

    model = DurationQuantileModel.load(target_dir / "raw")
    if selected == "calibrated_ml" and (target_dir / "calibrator.json").is_file():
        calibrator = DurationQuantileCalibrator.load(
            target_dir / "calibrator.json"
        )

        def predict(frame):
            raw = model.predict(frame)
            return quantile_dict_from_array(
                calibrator.predict_quantiles(raw)[0]
            )

        return predict

    def predict(frame):
        return quantile_dict_from_array(model.predict(frame)[0])

    return predict


def _event_probability_from_km_report(payload: dict) -> float:
    probabilities = payload.get("event_probability", [])
    for value in reversed(probabilities):
        if value is not None:
            return float(value)
    return 0.5


def _load_survival_event_predictor(target_dir: Path, entry: dict, horizon: int):
    from ml.swing_duration.calibration import SurvivalProbabilityCalibrator
    from ml.swing_duration.survival import DurationSurvivalModel

    selected = entry.get("selected", "abstain")
    artifacts = list(entry.get("artifacts", []))
    baseline_path = target_dir / "baseline.json"

    if selected == "abstain" or not artifacts:
        if baseline_path.is_file():
            payload = json.loads(
                baseline_path.read_text(encoding="utf-8")
            )
            event_probability = _event_probability_from_km_report(payload)

            def predict_probability(_frame):
                return event_probability

            return predict_probability
        return lambda _frame: 0.5

    model = DurationSurvivalModel.load(target_dir / "raw")
    if selected == "calibrated_ml" and (target_dir / "calibrator.json").is_file():
        calibrator = SurvivalProbabilityCalibrator.load(
            target_dir / "calibrator.json"
        )

        def predict_probability(frame):
            raw = model.predict_hazards(frame)
            calibrated = calibrator.predict_hazards(raw)
            return survival_event_probability(calibrated[0])

        return predict_probability

    def predict_probability(frame):
        return survival_event_probability(
            model.predict_hazards(frame)[0]
        )

    return predict_probability


def load_duration_bundle(duration_root: Path, scale: str) -> DurationTargetBundle:
    manifest_path = duration_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing duration manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scale_manifest = manifest.get("models", {}).get(scale)
    if scale_manifest is None:
        raise KeyError(f"Scale {scale} not present in duration manifest")

    horizon = SCALES[scale]
    scale_dir = duration_root / scale

    entries = {
        name: scale_manifest.get(name, {})
        for name in ("pivot", "confirmation", "survival")
    }

    pivot_predict = _load_quantile_bundle(
        scale_dir / "pivot",
        entries["pivot"],
        "pivot",
    )
    confirmation_predict = _load_quantile_bundle(
        scale_dir / "confirmation",
        entries["confirmation"],
        "confirmation",
    )
    survival_event_predict = _load_survival_event_predictor(
        scale_dir / "survival",
        entries["survival"],
        horizon,
    )

    return DurationTargetBundle(
        pivot_predict=pivot_predict,
        confirmation_predict=confirmation_predict,
        survival_event_predict=survival_event_predict,
        manifest_entries=entries,
    )


def inspect_dependency_paths(
    *,
    classifier: Path,
    magnitude: Path,
    duration: Path,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "classifier": {"path": str(classifier), "ok": classifier.is_dir()},
        "magnitude": {
            "path": str(magnitude),
            "ok": magnitude.is_dir(),
            "scales": {},
        },
        "duration": {"path": str(duration), "ok": False, "scales": {}},
        "horizon_alignment": True,
    }

    manifest = duration / "manifest.json"
    if manifest.is_file():
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        report["duration"]["ok"] = True
        report["duration"]["status"] = payload.get("status")
        for scale, horizon in SCALES.items():
            scale_info = payload.get("models", {}).get(scale, {})
            report["duration"]["scales"][scale] = {
                "horizon_bars": horizon,
                "targets": {
                    target: scale_info.get(target, {}).get("selected", "missing")
                    for target in ("pivot", "confirmation", "survival")
                },
            }

    trained = sorted(trained_magnitude_scales(magnitude))
    report["magnitude"]["trained_scales"] = trained
    report["magnitude"]["complete"] = trained == sorted(SCALES)
    for scale in SCALES:
        report["magnitude"]["scales"][scale] = {
            MAGNITUDE_TARGET: {
                side: magnitude_model_ready(magnitude, scale, side)
                for side in MAGNITUDE_SIDES
            }
        }

    magnitude_report = magnitude / "magnitude_report.json"
    if magnitude_report.is_file():
        report["magnitude"]["report"] = str(magnitude_report)

    swing_json = classifier / "swing.json"
    if swing_json.is_file():
        horizons = json.loads(swing_json.read_text(encoding="utf-8")).get(
            "horizons",
            {},
        )
        report["classifier"]["horizons"] = horizons
        report["horizon_alignment"] = dict(horizons) == SCALES

    return report