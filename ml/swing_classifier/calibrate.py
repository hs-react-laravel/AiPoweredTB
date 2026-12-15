"""Probability calibration and the legal swing-transition mask.

Temperature is a single positive scale on the class logits. A value above 1
softens an overconfident tree. The scale is chosen on the calibration block.

Highs and lows alternate. After a confirmed high the next event is a higher
low, a lower low, or no swing. After a confirmed low it is a higher high, a
lower high, or no swing. The mask zeros the other classes and renormalizes.
"""

from __future__ import annotations

import numpy as np

from data.errors import DataError

CLASSES = ("HH", "HL", "LH", "LL", "no_swing")
CLASS_INDEX = {name: index for index, name in enumerate(CLASSES)}
DISPLAY_NAMES = {"HH": "HH", "HL": "HL", "LH": "LH", "LL": "LL", "no_swing": "No swing"}
HIGH_NEXT = np.array([name in ("HL", "LL", "no_swing") for name in CLASSES])
LOW_NEXT = np.array([name in ("HH", "LH", "no_swing") for name in CLASSES])
NAMED_RELATIONS = ("HH", "HL", "LH", "LL")


class SwingError(DataError):
    """The swing classifier cannot be fit or applied."""


def class_weights(y_index: np.ndarray, *, n_class: int, cap: float) -> np.ndarray:
    """Inverse-frequency weights. Absent classes are left out of the average."""

    labels = np.asarray(y_index, dtype=np.int64)
    counts = np.bincount(labels, minlength=n_class).astype(np.float64)
    present = counts > 0
    if int(present.sum()) < 2:
        raise SwingError("class weights need at least two classes in the fit block")
    if not np.isfinite(cap) or cap < 1:
        raise SwingError("the class-weight cap must be at least 1")
    raw = np.ones(n_class, dtype=np.float64)
    raw[present] = counts.sum() / (float(present.sum()) * counts[present])
    raw = np.minimum(raw, float(cap))
    return raw[labels]


def legal_label_mask(labels: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """True where the label is a legal successor of the last confirmed swing."""

    names = np.asarray(labels, dtype=object)
    side = np.asarray(direction, dtype=np.float64)
    ok = np.zeros(names.shape[0], dtype=bool)
    up = side > 0
    down = side < 0
    flat = ~up & ~down
    if up.any():
        ok[up] = np.isin(names[up], ("HL", "LL", "no_swing"))
    if down.any():
        ok[down] = np.isin(names[down], ("HH", "LH", "no_swing"))
    if flat.any():
        ok[flat] = np.isin(names[flat], CLASSES)
    return ok


def allowed_classes(direction: np.ndarray) -> np.ndarray:
    """Boolean mask, one row per bar, over ``CLASSES``."""

    side = np.asarray(direction, dtype=np.float64)
    allowed = np.ones((side.shape[0], len(CLASSES)), dtype=bool)
    up = side > 0
    down = side < 0
    if up.any():
        allowed[up] = HIGH_NEXT
    if down.any():
        allowed[down] = LOW_NEXT
    return allowed


def legal_mask(proba: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Zero illegal transitions and renormalize. An empty row becomes uniform on the legal classes."""

    probabilities = np.asarray(proba, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(CLASSES):
        raise SwingError("probabilities must have one column per swing class")
    side = np.asarray(direction, dtype=np.float64)
    if side.shape[0] != probabilities.shape[0]:
        raise SwingError("each probability row needs the last swing direction")
    allowed = allowed_classes(side)
    masked = np.where(allowed, np.clip(probabilities, 0.0, None), 0.0)
    totals = masked.sum(axis=1, keepdims=True)
    empty = totals.squeeze(axis=1) <= 0
    if np.any(empty):
        masked[empty] = allowed[empty].astype(np.float64)
        totals = masked.sum(axis=1, keepdims=True)
    return masked / totals


def fit_temperature(
    proba: np.ndarray,
    y_index: np.ndarray,
    direction: np.ndarray | None = None,
) -> float:
    """Temperature minimizing calibration log loss. ``1`` is kept when it wins.

    When ``direction`` is set, each candidate is masked onto the legal
    transitions before the loss is measured. That is the distribution the
    classifier publishes.
    """

    logits = np.log(np.clip(np.asarray(proba, dtype=np.float64), 1e-15, 1.0))
    actual = np.asarray(y_index, dtype=np.int64)
    side = None if direction is None else np.asarray(direction, dtype=np.float64)

    def loss(temperature: float) -> float:
        scaled = _softmax(logits / temperature)
        if side is not None:
            scaled = legal_mask(scaled, side)
        chosen = scaled[np.arange(actual.size), actual]
        return float(-np.mean(np.log(np.clip(chosen, 1e-15, 1.0))))

    grid = np.exp(np.linspace(np.log(0.05), np.log(10.0), 80))
    best = float(grid[int(np.argmin([loss(float(temperature)) for temperature in grid]))])
    local = np.linspace(best * 0.85, best * 1.15, 41)
    local = local[(local >= 0.05) & (local <= 10.0)]
    best = float(local[int(np.argmin([loss(float(temperature)) for temperature in local]))])
    if loss(1.0) <= loss(best) + 1e-12:
        return 1.0
    return best


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Soften or sharpen class probabilities. ``temperature`` above 1 softens them."""

    if not np.isfinite(temperature) or temperature <= 0:
        raise SwingError("temperature must be a positive finite number")
    logits = np.log(np.clip(np.asarray(proba, dtype=np.float64), 1e-15, 1.0))
    return _softmax(logits / float(temperature))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)
