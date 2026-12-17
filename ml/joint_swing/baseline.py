"""Joint-layer benchmarks."""

from __future__ import annotations

from ml.joint_swing.config import DEFAULT_CLASSIFIER_FUSION_WEIGHT
from ml.joint_swing.evaluate import historical_majority_baseline


def default_classifier_fusion_weight() -> float:
    return DEFAULT_CLASSIFIER_FUSION_WEIGHT


def majority_family_baseline(frame) -> str:
    return historical_majority_baseline(frame)