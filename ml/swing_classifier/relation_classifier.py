"""Conditional higher-vs-lower relation classifier helpers."""

from __future__ import annotations

import numpy as np

from ml.swing_classifier.calibrate import NAMED_RELATIONS

_HIGHER = frozenset(("HH", "HL"))
_LOWER = frozenset(("LH", "LL"))


def relation_higher_label_index(label_names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``1`` for HH/HL, ``0`` for LH/LL. Excludes no swing and unknown labels."""

    names = np.asarray(label_names, dtype=object)
    mask = np.isin(names, NAMED_RELATIONS)
    encoded = np.zeros(names.shape[0], dtype=np.int64)
    higher = np.isin(names, list(_HIGHER))
    lower = np.isin(names, list(_LOWER))
    encoded[higher] = 1
    encoded[lower] = 0
    valid = mask & (higher | lower)
    return encoded, valid


def relation_side_masks(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Masks for high-side (after low) and low-side (after high) relation models."""

    side = np.asarray(direction, dtype=np.float64)
    after_low = side < 0
    after_high = side > 0
    return after_low, after_high