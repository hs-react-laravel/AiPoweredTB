"""Two-stage swing classification: activity then continuation versus reversal."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np

from ml.swing_classifier.calibrate import CLASS_INDEX, CLASSES, legal_mask
from ml.swing_classifier.staged_probability import staged_legal_probabilities


def event_label_index(label_names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Binary event labels and a mask for rows that participate."""

    names = np.asarray(label_names, dtype=object)
    mask = np.isin(names, CLASSES)
    encoded = np.zeros(names.shape[0], dtype=np.int64)
    encoded[names != "no_swing"] = 1
    return encoded, mask


def shape_label_index(label_names: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Continuation versus reversal among named swings. ``1`` is continuation."""

    names = np.asarray(label_names, dtype=object)
    side = np.asarray(direction, dtype=np.float64)
    mask = np.zeros(names.shape[0], dtype=bool)
    encoded = np.zeros(names.shape[0], dtype=np.int64)
    up = side > 0
    down = side < 0
    for index, (name, after_up, after_down) in enumerate(zip(names, up, down)):
        if after_up and name in ("HL", "LL"):
            mask[index] = True
            encoded[index] = 1 if name == "LL" else 0
        elif after_down and name in ("HH", "LH"):
            mask[index] = True
            encoded[index] = 1 if name == "HH" else 0
    return encoded, mask


def binary_two_column(proba: np.ndarray) -> np.ndarray:
    positive = np.clip(np.asarray(proba, dtype=np.float64).reshape(-1), 0.0, 1.0)
    return np.column_stack([1.0 - positive, positive])


def combine_probabilities(
    p_event: np.ndarray,
    p_higher: np.ndarray,
    last_direction: np.ndarray,
) -> np.ndarray:
    """Map event and higher/lower relation odds into five swing classes."""

    event = np.clip(np.asarray(p_event, dtype=np.float64).reshape(-1), 0.0, 1.0)
    higher = np.clip(np.asarray(p_higher, dtype=np.float64).reshape(-1), 0.0, 1.0)
    direction = np.asarray(last_direction, dtype=np.float64).reshape(-1)
    if not (event.ndim == higher.ndim == direction.ndim == 1 and len(event) == len(higher) == len(direction)):
        raise ValueError("invalid input dimensions")
    if not np.isfinite(event).all() or not np.isfinite(higher).all():
        raise ValueError("invalid probabilities")
    if not np.isin(direction, [-1.0, 1.0]).all():
        raise ValueError("confirmed swing required")
    count = event.shape[0]
    out = np.zeros((count, len(CLASSES)), dtype=np.float64)
    lower = 1.0 - higher
    quiet = 1.0 - event
    after_high = direction > 0
    after_low = direction < 0
    out[after_low, CLASS_INDEX["HH"]] = event[after_low] * higher[after_low]
    out[after_low, CLASS_INDEX["LH"]] = event[after_low] * lower[after_low]
    out[after_high, CLASS_INDEX["HL"]] = event[after_high] * higher[after_high]
    out[after_high, CLASS_INDEX["LL"]] = event[after_high] * lower[after_high]
    out[:, CLASS_INDEX["no_swing"]] = quiet
    totals = out.sum(axis=1, keepdims=True)
    totals = np.where(totals > 0, totals, 1.0)
    return out / totals


def combine_hierarchical(
    event_proba: np.ndarray,
    shape_proba: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    """Map activity and shape probabilities into the five swing classes."""

    event = np.asarray(event_proba, dtype=np.float64)
    shape = np.asarray(shape_proba, dtype=np.float64)
    side = np.asarray(direction, dtype=np.float64)
    if event.ndim != 2 or event.shape[1] != 2:
        raise ValueError("event_proba must be Nx2")
    if shape.ndim != 2 or shape.shape[1] != 2:
        raise ValueError("shape_proba must be Nx2")
    if side.shape[0] != event.shape[0]:
        raise ValueError("direction must match event rows")
    count = event.shape[0]
    out = np.zeros((count, len(CLASSES)), dtype=np.float64)
    p_event = np.clip(event[:, 1], 0.0, 1.0)
    p_cont = np.clip(shape[:, 1], 0.0, 1.0)
    p_rev = 1.0 - p_cont
    p_quiet = 1.0 - p_event
    up = side > 0
    down = side < 0
    out[up, CLASS_INDEX["LL"]] = p_event[up] * p_cont[up]
    out[up, CLASS_INDEX["HL"]] = p_event[up] * p_rev[up]
    out[down, CLASS_INDEX["HH"]] = p_event[down] * p_cont[down]
    out[down, CLASS_INDEX["LH"]] = p_event[down] * p_rev[down]
    out[:, CLASS_INDEX["no_swing"]] = p_quiet
    totals = out.sum(axis=1, keepdims=True)
    totals = np.where(totals > 0, totals, 1.0)
    return out / totals


def blend_probabilities(flat: np.ndarray, hierarchical: np.ndarray, weight: float) -> np.ndarray:
    """Convex blend of flat multiclass and hierarchical probabilities."""

    if not 0.0 <= weight <= 1.0:
        raise ValueError("blend weight must be between 0 and 1")
    mixed = (1.0 - weight) * np.asarray(flat, dtype=np.float64) + weight * np.asarray(
        hierarchical, dtype=np.float64
    )
    totals = mixed.sum(axis=1, keepdims=True)
    totals = np.where(totals > 0, totals, 1.0)
    return mixed / totals


def hierarchical_probabilities_v2(
    event_booster: lgb.Booster,
    event_iteration: int,
    relation_booster: lgb.Booster | None,
    relation_iteration: int | None,
    relation_high_booster: lgb.Booster | None,
    relation_high_iteration: int | None,
    relation_low_booster: lgb.Booster | None,
    relation_low_iteration: int | None,
    matrix: np.ndarray,
    direction: np.ndarray,
    *,
    split_relations: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine dedicated event and relation boosters into a legal five-class matrix."""

    event_positive = np.clip(
        np.asarray(event_booster.predict(matrix, num_iteration=event_iteration), dtype=np.float64).reshape(-1),
        0.0,
        1.0,
    )
    count = event_positive.shape[0]
    higher = np.full(count, 0.5, dtype=np.float64)
    side = np.asarray(direction, dtype=np.float64)
    if split_relations:
        after_low = side < 0
        after_high = side > 0
        if relation_high_booster is not None and after_low.any():
            higher[after_low] = np.clip(
                relation_high_booster.predict(matrix[after_low], num_iteration=relation_high_iteration or 1),
                0.0,
                1.0,
            )
        if relation_low_booster is not None and after_high.any():
            higher[after_high] = np.clip(
                relation_low_booster.predict(matrix[after_high], num_iteration=relation_low_iteration or 1),
                0.0,
                1.0,
            )
    elif relation_booster is not None:
        higher = np.clip(
            np.asarray(relation_booster.predict(matrix, num_iteration=relation_iteration or 1), dtype=np.float64).reshape(
                -1
            ),
            0.0,
            1.0,
        )
    combined = combine_probabilities(event_positive, higher, side)
    return legal_mask(combined, side), event_positive, higher


def hierarchical_probabilities_staged(
    event_booster: lgb.Booster,
    event_iteration: int,
    direction_booster: lgb.Booster,
    direction_iteration: int,
    matrix: np.ndarray,
    direction: np.ndarray,
    *,
    event_calibrator=None,
    direction_calibrator=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stage 1 swing event and stage 2 HIGH-vs-LOW family, merged into five classes."""

    from ml.swing_classifier.binary_calibration import apply_binary_calibrator

    event_positive = apply_binary_calibrator(
        event_booster.predict(matrix, num_iteration=event_iteration),
        event_calibrator,
    )
    high_given_swing = apply_binary_calibrator(
        direction_booster.predict(matrix, num_iteration=direction_iteration),
        direction_calibrator,
    )
    combined = staged_legal_probabilities(event_positive, high_given_swing, direction)
    return combined, event_positive, high_given_swing