"""Errors raised by the research foundation."""

from __future__ import annotations

import math

import numpy as np

from data.errors import DataError

FRAMEWORK_NAME = "SmartBS Research Foundation"
FRAMEWORK_VERSION = "1.0.0"


class ResearchError(DataError):
    """A split, a cost, a registry record, or a score breaks the research contract."""


def require_int(name: str, value: object, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ResearchError(f"{name} must be an integer")
    number = int(value)
    if minimum is not None and number < minimum:
        raise ResearchError(f"{name} must be an integer >= {minimum}")
    return number


def require_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ResearchError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ResearchError(f"{name} must be a finite number")
    return number


def require_fraction(name: str, value: object) -> float:
    number = require_finite(name, value)
    if number <= 0 or number >= 1:
        raise ResearchError(f"{name} must be a fraction in (0, 1)")
    return number


def json_ready(value: object, path: str = "value") -> object:
    """Return a JSON-safe copy. Non-finite numbers are rejected."""

    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ResearchError(f"{path} must be finite")
        return number
    if isinstance(value, dict):
        ready = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ResearchError(f"{path} keys must be strings")
            ready[key] = json_ready(item, f"{path}.{key}")
        return ready
    if isinstance(value, (list, tuple)):
        return [json_ready(item, f"{path}[{index}]") for index, item in enumerate(value)]
    raise ResearchError(f"{path} must be JSON data ({type(value).__name__})")
