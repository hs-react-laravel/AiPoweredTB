"""Combine classifier and survival event probabilities (V1)."""

from __future__ import annotations

from ml.joint_swing.config import DEFAULT_CLASSIFIER_FUSION_WEIGHT, PROBABILITY_TOLERANCE


def _clip_probability(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def fuse_event_probability(
    classifier_event: float,
    survival_event: float,
    *,
    classifier_weight: float = DEFAULT_CLASSIFIER_FUSION_WEIGHT,
) -> float:
    if not 0.0 <= classifier_weight <= 1.0:
        raise ValueError("classifier_weight must be between 0 and 1")

    classifier_event = _clip_probability(classifier_event)
    survival_event = _clip_probability(survival_event)
    weight = float(classifier_weight)

    fused = weight * classifier_event + (1.0 - weight) * survival_event
    return _clip_probability(fused)


def redistribute_swing_probabilities(
    *,
    p_high: float,
    p_low: float,
    p_no_event: float,
    fused_event: float,
) -> dict[str, float]:
    p_high = _clip_probability(p_high)
    p_low = _clip_probability(p_low)
    p_no_event = _clip_probability(p_no_event)

    total = p_high + p_low + p_no_event
    if abs(total - 1.0) > PROBABILITY_TOLERANCE:
        raise ValueError("Classifier swing probabilities must sum to 1")

    directional = p_high + p_low
    if directional <= PROBABILITY_TOLERANCE:
        return {
            "HIGH": 0.0,
            "LOW": 0.0,
            "NO_EVENT": _clip_probability(1.0 - fused_event),
        }

    fused_event = _clip_probability(fused_event)
    p_high_joint = fused_event * (p_high / directional)
    p_low_joint = fused_event * (p_low / directional)
    p_no_joint = _clip_probability(1.0 - fused_event)

    out = {
        "HIGH": p_high_joint,
        "LOW": p_low_joint,
        "NO_EVENT": p_no_joint,
    }
    total = sum(out.values())
    if abs(total - 1.0) > PROBABILITY_TOLERANCE:
        raise ValueError("Fused probabilities must sum to 1")
    return out


def redistribute_structure_probabilities(
    *,
    p_hh: float,
    p_hl: float,
    p_lh: float,
    p_ll: float,
    p_no_event: float,
    fused_event: float,
) -> dict[str, float]:
    families = redistribute_swing_probabilities(
        p_high=p_hh + p_lh,
        p_low=p_hl + p_ll,
        p_no_event=p_no_event,
        fused_event=fused_event,
    )

    directional = p_hh + p_hl + p_lh + p_ll
    if directional <= PROBABILITY_TOLERANCE:
        return {
            "HH": 0.0,
            "HL": 0.0,
            "LH": 0.0,
            "LL": 0.0,
            "NO_EVENT": families["NO_EVENT"],
        }

    scale = fused_event / directional
    return {
        "HH": p_hh * scale,
        "HL": p_hl * scale,
        "LH": p_lh * scale,
        "LL": p_ll * scale,
        "NO_EVENT": families["NO_EVENT"],
    }