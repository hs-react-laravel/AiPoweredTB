"""Cumulative event distributions, monotonic correction, and structural blending."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression


def enforce_monotonic(horizons: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Isotonic regression so cumulative swing probability does not decrease with horizon."""

    model = IsotonicRegression(increasing=True, y_min=0.0, y_max=1.0)
    return model.fit_transform(
        np.asarray(horizons, dtype=float),
        np.asarray(probabilities, dtype=float),
    )


def enforce_monotonic_batch(
    horizons: np.ndarray,
    probability_matrix: np.ndarray,
) -> np.ndarray:
    """Correct each row of ``probability_matrix`` (rows × horizons)."""

    horizon_axis = np.asarray(horizons, dtype=float)
    matrix = np.asarray(probability_matrix, dtype=np.float64)
    corrected = np.empty_like(matrix)
    for row in range(matrix.shape[0]):
        corrected[row] = enforce_monotonic(horizon_axis, matrix[row])
    return corrected


def monotonic_violation_rate(horizons: np.ndarray, probabilities: np.ndarray) -> float:
    """Fraction of adjacent horizon pairs where cumulative probability decreases."""

    h = np.asarray(horizons, dtype=float)
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim == 1:
        if p.size < 2:
            return 0.0
        order = np.argsort(h)
        sorted_p = p[order]
        return float(np.mean(sorted_p[1:] < sorted_p[:-1]))
    violations = 0
    pairs = 0
    order = np.argsort(h)
    sorted_p = p[:, order]
    for row in sorted_p:
        if row.size < 2:
            continue
        violations += int(np.sum(row[1:] < row[:-1]))
        pairs += row.size - 1
    return float(violations / pairs) if pairs else 0.0


def hazard_to_distribution(hazard: np.ndarray) -> dict[str, np.ndarray]:
    """Convert step hazards into survival, cumulative event probability, and event PMF."""

    h = np.clip(np.asarray(hazard, dtype=float), 0.0, 1.0)
    survival = np.cumprod(1.0 - h)
    cumulative = 1.0 - survival
    previous_survival = np.concatenate(([1.0], survival[:-1]))
    event_pmf = previous_survival * h
    return {
        "survival": survival,
        "cumulative": cumulative,
        "event_pmf": event_pmf,
    }


def cumulative_at_horizons(step_cumulative: np.ndarray, horizons: np.ndarray) -> np.ndarray:
    """Map step-indexed cumulative probabilities onto configured horizon bar counts."""

    cumulative = np.asarray(step_cumulative, dtype=np.float64)
    values = []
    for horizon in horizons:
        index = int(horizon) - 1
        if index < 0:
            values.append(0.0)
        elif index >= cumulative.size:
            values.append(float(cumulative[-1]) if cumulative.size else 0.0)
        else:
            values.append(float(cumulative[index]))
    return np.asarray(values, dtype=np.float64)


def combine_event_with_structure(
    five_class_proba: np.ndarray,
    p_event: np.ndarray,
    *,
    named_indices: tuple[int, ...],
    no_swing_index: int,
) -> np.ndarray:
    """Rescale named-class mass by ``p_event``; remaining mass is no swing (section 10)."""

    combined = np.asarray(five_class_proba, dtype=np.float64).copy()
    event = np.clip(np.asarray(p_event, dtype=np.float64), 0.0, 1.0)
    named = combined[:, list(named_indices)]
    denom = np.maximum(named.sum(axis=1, keepdims=True), 1e-12)
    conditional = named / denom
    combined[:, list(named_indices)] = conditional * event[:, None]
    combined[:, no_swing_index] = 1.0 - event
    combined = np.clip(combined, 0.0, 1.0)
    row_sum = combined.sum(axis=1, keepdims=True)
    combined /= np.maximum(row_sum, 1e-12)
    return combined