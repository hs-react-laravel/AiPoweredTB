"""Normalized prediction schemas for Weeks 10–12 and joint output."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
QUANTILE_KEYS = tuple(f"q{int(100 * q)}" for q in QUANTILES)


def quantile_dict_from_array(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.shape != (len(QUANTILES),):
        raise ValueError("Expected one value per training quantile")
    if not np.isfinite(array).all():
        raise ValueError("Non-finite quantile values")
    return {
        key: float(value)
        for key, value in zip(QUANTILE_KEYS, array)
    }


def quantile_dict_from_mapping(mapping: Mapping[str, Any]) -> dict[str, float]:
    missing = [key for key in QUANTILE_KEYS if key not in mapping]
    if missing:
        raise ValueError(f"Missing quantiles: {missing}")
    return {key: float(mapping[key]) for key in QUANTILE_KEYS}


def subset_quantiles(
    quantiles: Mapping[str, float],
    *,
    keys: tuple[str, ...] = ("q10", "q50", "q90"),
) -> dict[str, float]:
    return {key: float(quantiles[key]) for key in keys}


def swing_family_probabilities(
    p_hh: float,
    p_hl: float,
    p_lh: float,
    p_ll: float,
    p_no_event: float,
) -> dict[str, float]:
    return {
        "HIGH": float(p_hh + p_lh),
        "LOW": float(p_hl + p_ll),
        "NO_EVENT": float(p_no_event),
    }


def structure_probabilities(
    p_hh: float,
    p_hl: float,
    p_lh: float,
    p_ll: float,
    p_no_event: float,
) -> dict[str, float]:
    return {
        "HH": float(p_hh),
        "HL": float(p_hl),
        "LH": float(p_lh),
        "LL": float(p_ll),
        "NO_EVENT": float(p_no_event),
    }