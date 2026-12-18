"""HIGH vs LOW swing family labels for staged event–direction models."""

from __future__ import annotations

import numpy as np

from ml.swing_classifier.calibrate import NAMED_RELATIONS

_HIGH_FAMILY = frozenset(("HH", "LH"))
_LOW_FAMILY = frozenset(("HL", "LL"))


def direction_family_label_index(label_names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``1`` for HIGH family (HH/LH), ``0`` for LOW family (HL/LL). Excludes no swing."""

    names = np.asarray(label_names, dtype=object)
    mask = np.isin(names, NAMED_RELATIONS)
    encoded = np.zeros(names.shape[0], dtype=np.int64)
    high = np.isin(names, list(_HIGH_FAMILY))
    low = np.isin(names, list(_LOW_FAMILY))
    encoded[high] = 1
    encoded[low] = 0
    valid = mask & (high | low)
    return encoded, valid


def structure_family_index(label_names: np.ndarray) -> np.ndarray:
    """Map named relations to family index (``1`` HIGH, ``0`` LOW). No-swing is ``-1``."""

    names = np.asarray(label_names, dtype=object)
    out = np.full(names.shape[0], -1, dtype=np.int64)
    out[np.isin(names, list(_HIGH_FAMILY))] = 1
    out[np.isin(names, list(_LOW_FAMILY))] = 0
    return out