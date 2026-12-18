"""Shared training and inference probability path for swing classifiers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ml.swing_classifier.calibrate import apply_temperature, legal_mask
from ml.swing_classifier.hierarchical import (
    binary_two_column,
    blend_probabilities,
    combine_hierarchical,
    hierarchical_probabilities_staged,
    hierarchical_probabilities_v2,
)

if TYPE_CHECKING:
    from ml.swing_classifier.predict import SwingClassifier


def compute_scale_probabilities(
    classifier: SwingClassifier,
    scale: str,
    feature_matrix: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    """Temperature scaling, hierarchical blend, and legal transition mask."""

    from ml.swing_classifier.binary_calibration import calibrator_from_dict

    matrix = np.asarray(feature_matrix, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64).reshape(-1)
    if matrix.shape[0] != direction.shape[0]:
        raise ValueError("feature rows must match direction rows")
    raw = np.asarray(
        classifier.boosters[scale].predict(matrix, num_iteration=classifier.iterations[scale]),
        dtype=np.float64,
    )
    scaled = apply_temperature(raw, classifier.temperatures[scale])
    flat = legal_mask(scaled, direction)
    blend_weight = float(classifier.hierarchical_blend.get(scale, 0.0))
    event_model = classifier.event_boosters.get(scale)
    shape_model = classifier.shape_boosters.get(scale)
    variant = getattr(classifier.swing_params, "hierarchical_variant", "legacy")
    hierarchical_matrix = None
    if event_model is not None and variant == "D" and blend_weight > 0:
        direction_model = classifier.shape_boosters.get(scale)
        if direction_model is not None:
            cal = classifier.staged_head_calibrators.get(scale) or {}
            raw_hier, _, _ = hierarchical_probabilities_staged(
                event_model,
                classifier.event_iterations[scale],
                direction_model,
                classifier.shape_iterations.get(scale) or 1,
                matrix,
                direction,
                event_calibrator=calibrator_from_dict(cal.get("event")),
                direction_calibrator=calibrator_from_dict(cal.get("direction")),
            )
            temperature = float(classifier.hierarchical_temperatures.get(scale, 1.0))
            hierarchical_matrix = legal_mask(apply_temperature(raw_hier, temperature), direction)
    elif event_model is not None and variant in ("B", "C") and blend_weight > 0:
        split_relations = variant == "C"
        raw_hier, _, _ = hierarchical_probabilities_v2(
            event_model,
            classifier.event_iterations[scale],
            shape_model,
            classifier.shape_iterations.get(scale),
            classifier.relation_high_boosters.get(scale),
            classifier.relation_high_iterations.get(scale),
            classifier.relation_low_boosters.get(scale),
            classifier.relation_low_iterations.get(scale),
            matrix,
            direction,
            split_relations=split_relations,
        )
        temperature = float(classifier.hierarchical_temperatures.get(scale, 1.0))
        hierarchical_matrix = legal_mask(apply_temperature(raw_hier, temperature), direction)
    elif event_model is not None and shape_model is not None and blend_weight > 0:
        event_raw = binary_two_column(
            event_model.predict(matrix, num_iteration=classifier.event_iterations[scale])
        )
        shape_raw = binary_two_column(
            shape_model.predict(matrix, num_iteration=classifier.shape_iterations[scale])
        )
        temperature = float(classifier.hierarchical_temperatures.get(scale, 1.0))
        hierarchical_matrix = legal_mask(
            combine_hierarchical(
                apply_temperature(event_raw, temperature),
                apply_temperature(shape_raw, temperature),
                direction,
            ),
            direction,
        )
    if hierarchical_matrix is not None:
        return blend_probabilities(flat, hierarchical_matrix, blend_weight)
    return flat