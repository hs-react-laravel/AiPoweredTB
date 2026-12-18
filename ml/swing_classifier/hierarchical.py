"""Two-stage swing classification: activity then continuation versus reversal."""

from __future__ import annotations

import numpy as np

from ml.swing_classifier.calibrate import CLASS_INDEX, CLASSES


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