"""Selective prediction: swing, no_swing, or uncertain (abstain)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml.swing_classifier.calibrate import CLASS_INDEX, CLASSES, NAMED_RELATIONS
from ml.swing_classifier.staged_probability import (
    FAMILY_HIGH,
    FAMILY_LOW,
    FAMILY_NO_SWING,
    family_probabilities_from_five_class,
)


@dataclass(frozen=True)
class ConfidencePolicy:
    min_event_probability: float = 0.75
    max_no_swing_probability: float = 0.35
    min_relation_probability: float = 0.65


def named_event_probability(probabilities: dict[str, float]) -> float:
    return float(sum(float(probabilities.get(name, 0.0)) for name in NAMED_RELATIONS))


def family_swing_probabilities(probabilities: dict[str, float]) -> dict[str, float]:
    """HIGH / LOW / NO_SWING masses implied by the five-class distribution."""

    row = np.array(
        [[float(probabilities.get(name, 0.0)) for name in CLASSES]],
        dtype=np.float64,
    )
    families = family_probabilities_from_five_class(row)
    return {
        FAMILY_HIGH: float(families[FAMILY_HIGH][0]),
        FAMILY_LOW: float(families[FAMILY_LOW][0]),
        FAMILY_NO_SWING: float(families[FAMILY_NO_SWING][0]),
    }


def conditional_direction_given_swing(probabilities: dict[str, float]) -> float | None:
    """P(HIGH | swing) from HH/LH vs HL/LL named mass."""

    p_high = float(probabilities.get("HH", 0.0) + probabilities.get("LH", 0.0))
    p_low = float(probabilities.get("HL", 0.0) + probabilities.get("LL", 0.0))
    directional = p_high + p_low
    if directional <= 0:
        return None
    return p_high / directional


def conditional_relation_probabilities(
    probabilities: dict[str, float],
) -> dict[str, float]:
    """Higher vs lower split among named classes, conditioned on a swing event."""

    named = {name: float(probabilities.get(name, 0.0)) for name in NAMED_RELATIONS}
    total = sum(named.values())
    if total <= 0:
        return {}
    return {name: value / total for name, value in named.items() if value > 0}


def apply_confidence_policy(
    probabilities: dict[str, float],
    *,
    policy: ConfidencePolicy | None = None,
) -> tuple[str, str, float]:
    """Return ``(decision_class, status, confidence)`` where status is swing | no_swing | uncertain."""

    policy = policy or ConfidencePolicy()
    probs = {name: float(np.clip(probabilities.get(name, 0.0), 0.0, 1.0)) for name in CLASS_INDEX}
    p_event = named_event_probability(probs)
    p_no = float(probs.get("no_swing", 0.0))
    predicted = max(probs, key=probs.get)
    confidence = float(probs[predicted])

    if p_event >= policy.min_event_probability:
        if predicted == "no_swing":
            return "no_swing", "no_swing", p_no
        if confidence >= policy.min_relation_probability:
            return predicted, "swing", confidence
        return predicted, "uncertain", confidence

    if p_no >= policy.min_event_probability:
        return "no_swing", "no_swing", p_no

    return predicted, "uncertain", confidence