"""Joint prediction metrics and validation gates."""

from __future__ import annotations

import math
from typing import Mapping


def multiclass_log_loss(
    probabilities: Mapping[str, float],
    label: str,
) -> float:
    probability = float(probabilities[label])
    return -math.log(max(probability, 1e-15))


def brier_score(probability: float, outcome: int) -> float:
    probability = float(probability)
    return (probability - float(outcome)) ** 2