"""Load persisted Week 13 joint training artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from ml.joint_swing.calibration import JointConfidenceModel
from ml.joint_swing.config import DEFAULT_CLASSIFIER_FUSION_WEIGHT
from ml.joint_swing.dependency import load_dependency
from ml.joint_swing.fusion_train import load_fusion_model
from ml.joint_swing.pivot_classifier import PivotTimingClassifier


def scale_dir(joint_root: Path, scale: str) -> Path:
    return Path(joint_root) / scale


def load_scale_artifacts(
    joint_root: Path,
    scale: str,
) -> dict:
    root = scale_dir(joint_root, scale)
    fusion_path = root / "fusion.json"
    classifier_weight = DEFAULT_CLASSIFIER_FUSION_WEIGHT
    fusion_report: dict | None = None
    if fusion_path.is_file():
        fusion_report = load_fusion_model(fusion_path)
        classifier_weight = float(
            fusion_report.get("classifier_weight", classifier_weight)
        )

    dependency_path = root / "dependency.json"
    dependency = (
        load_dependency(dependency_path)
        if dependency_path.is_file()
        else {"supported": False}
    )

    confidence_path = root / "confidence.json"
    confidence = (
        JointConfidenceModel.load(confidence_path)
        if confidence_path.is_file()
        else None
    )

    pivot_path = root / "pivot_classifier.json"
    pivot_classifier = (
        PivotTimingClassifier.load(pivot_path)
        if pivot_path.is_file()
        else None
    )

    manifest_path = Path(joint_root) / "manifest.json"
    manifest = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    return {
        "classifier_weight": classifier_weight,
        "fusion": fusion_report,
        "dependency": dependency,
        "confidence": confidence,
        "pivot_classifier": pivot_classifier,
        "manifest": manifest,
    }


def default_fusion_weight(joint_root: Path | None, scale: str) -> float:
    if joint_root is None:
        return DEFAULT_CLASSIFIER_FUSION_WEIGHT
    fusion_path = scale_dir(joint_root, scale) / "fusion.json"
    if not fusion_path.is_file():
        return DEFAULT_CLASSIFIER_FUSION_WEIGHT
    return float(load_fusion_model(fusion_path).get("classifier_weight", 0.5))