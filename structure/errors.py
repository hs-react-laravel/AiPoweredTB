"""Errors raised while detecting swings."""

from __future__ import annotations

import math

import numpy as np

from data.errors import DataError


class StructureError(DataError):
    """A candle series or a reversal threshold cannot be turned into swings."""


def require_int(name: str, value: object, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise StructureError(f"{name} must be an integer")
    number = int(value)
    if minimum is not None and number < minimum:
        raise StructureError(f"{name} must be an integer >= {minimum}")
    return number


def require_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise StructureError(f"{name} must be a positive finite number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise StructureError(f"{name} must be a positive finite number")
    return number


def require_label(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StructureError(f"{name} must be a non-empty string")
    return value.strip()
