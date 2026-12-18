"""Stage 1 event and stage 2 direction probabilities (release 1.2.0 architecture)."""

from __future__ import annotations

import numpy as np

from ml.swing_classifier.calibrate import CLASS_INDEX, CLASSES, legal_mask

FAMILY_HIGH = "HIGH"
FAMILY_LOW = "LOW"
FAMILY_NO_SWING = "NO_SWING"
FAMILY_CLASSES = (FAMILY_HIGH, FAMILY_LOW, FAMILY_NO_SWING)


def _clip01(values: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=np.float64).reshape(-1), 0.0, 1.0)


def combine_family_probabilities(
    p_event: np.ndarray,
    p_high_given_swing: np.ndarray,
) -> dict[str, np.ndarray]:
    """P(NO_SWING)=1-P(E); P(HIGH)=P(E)*P(H|E); P(LOW)=P(E)*P(L|E)."""

    event = _clip01(p_event)
    high_cond = _clip01(p_high_given_swing)
    low_cond = 1.0 - high_cond
    quiet = 1.0 - event
    high = event * high_cond
    low = event * low_cond
    total = quiet + high + low
    total = np.where(total > 0, total, 1.0)
    return {
        FAMILY_HIGH: high / total,
        FAMILY_LOW: low / total,
        FAMILY_NO_SWING: quiet / total,
    }


def combine_family_probabilities_scalar(p_event: float, p_high_given_swing: float) -> dict[str, float]:
    arrays = combine_family_probabilities(
        np.array([p_event], dtype=np.float64),
        np.array([p_high_given_swing], dtype=np.float64),
    )
    return {key: float(value[0]) for key, value in arrays.items()}


def family_probabilities_from_five_class(proba: np.ndarray) -> dict[str, np.ndarray]:
    """Derive family masses from a five-class probability matrix."""

    matrix = np.asarray(proba, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(CLASSES):
        raise ValueError("proba must be Nx5")
    high = matrix[:, CLASS_INDEX["HH"]] + matrix[:, CLASS_INDEX["LH"]]
    low = matrix[:, CLASS_INDEX["HL"]] + matrix[:, CLASS_INDEX["LL"]]
    quiet = matrix[:, CLASS_INDEX["no_swing"]]
    total = high + low + quiet
    total = np.where(total > 0, total, 1.0)
    return {
        FAMILY_HIGH: high / total,
        FAMILY_LOW: low / total,
        FAMILY_NO_SWING: quiet / total,
    }


def staged_to_five_class(
    p_event: np.ndarray,
    p_high_given_swing: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    """Expand staged event and direction odds into HH/HL/LH/LL/no_swing."""

    event = _clip01(p_event)
    high_cond = _clip01(p_high_given_swing)
    low_cond = 1.0 - high_cond
    quiet = 1.0 - event
    side = np.asarray(direction, dtype=np.float64).reshape(-1)
    if side.shape[0] != event.shape[0]:
        raise ValueError("direction must match event rows")
    count = event.shape[0]
    out = np.zeros((count, len(CLASSES)), dtype=np.float64)
    after_low = side < 0
    after_high = side > 0
    out[after_low, CLASS_INDEX["HH"]] = event[after_low] * high_cond[after_low]
    out[after_low, CLASS_INDEX["LH"]] = event[after_low] * low_cond[after_low]
    out[after_high, CLASS_INDEX["HL"]] = event[after_high] * high_cond[after_high]
    out[after_high, CLASS_INDEX["LL"]] = event[after_high] * low_cond[after_high]
    out[:, CLASS_INDEX["no_swing"]] = quiet
    totals = out.sum(axis=1, keepdims=True)
    totals = np.where(totals > 0, totals, 1.0)
    return out / totals


def staged_legal_probabilities(
    p_event: np.ndarray,
    p_high_given_swing: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    """Staged combine then restrict to legal swing transitions."""

    return legal_mask(staged_to_five_class(p_event, p_high_given_swing, direction), direction)