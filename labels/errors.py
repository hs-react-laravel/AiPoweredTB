"""Errors raised while building future-structure labels."""

from __future__ import annotations

import math

import numpy as np

from data.errors import DataError


class LabelError(DataError):
    """A candle series, swing path, or label frame breaks the labeling contract."""


def require_int(name: str, value: object, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise LabelError(f"{name} must be an integer")
    number = int(value)
    if minimum is not None and number < minimum:
        raise LabelError(f"{name} must be an integer >= {minimum}")
    return number


def finite_or_nan(value: object) -> float:
    """Float value, preserving a missing target as NaN."""

    if value is None:
        return math.nan
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise LabelError("a label value must be numeric") from exc
    if math.isnan(number):
        return math.nan
    if not math.isfinite(number):
        raise LabelError("a label value must be finite or missing")
    return number
