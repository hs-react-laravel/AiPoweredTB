"""Shared scale horizons and Week 13 defaults."""

from __future__ import annotations

MODEL_VERSION = "joint_swing_v1"

SCALES = {
    "micro": 9,
    "intermediate": 45,
    "major": 213,
}

BAR_MINUTES = 15
BARS_PER_HOUR = 4
BARS_PER_DAY = 24 * BARS_PER_HOUR
MS_PER_DAY = 24 * 60 * 60 * 1000

DAY_WINDOW_CHOICES = (90, 180, 360, 720)

MAGNITUDE_TARGET = "price_delta_atr"

DURATION_TARGETS = ("pivot", "confirmation", "survival")

DEFAULT_CLASSIFIER_FUSION_WEIGHT = 0.5

PROBABILITY_TOLERANCE = 1e-6

STRUCTURE_TO_FAMILY = {
    "HH": "HIGH",
    "LH": "HIGH",
    "HL": "LOW",
    "LL": "LOW",
    "no_swing": "NO_EVENT",
}