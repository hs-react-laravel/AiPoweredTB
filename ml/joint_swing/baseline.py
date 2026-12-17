"""Joint-layer benchmarks (V1 defaults)."""

from __future__ import annotations

from ml.joint_swing.config import DEFAULT_CLASSIFIER_FUSION_WEIGHT


def default_classifier_fusion_weight() -> float:
    return DEFAULT_CLASSIFIER_FUSION_WEIGHT