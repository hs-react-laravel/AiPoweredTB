"""Horizon grids for multi-horizon event probability experiments."""

from __future__ import annotations

import numpy as np

# H1–H4 per scale; H3 is replaced at training time by the coverage horizon when provided.
DEFAULT_HORIZON_GRID: dict[str, tuple[int, int, int, int]] = {
    "micro": (3, 6, 9, 15),
    "intermediate": (12, 24, 47, 72),
    "major": (48, 96, 197, 288),
}

REFERENCE_HORIZON_INDEX = 2  # H3 — matches legacy single-horizon evaluation


def _unique_increasing_horizons(values: list[int]) -> tuple[int, ...]:
    """Ensure strictly increasing horizons after scaling (duplicate bars break shared MH scoring)."""

    ordered: list[int] = []
    for raw in values:
        step = max(1, int(raw))
        if ordered and step <= ordered[-1]:
            step = ordered[-1] + 1
        ordered.append(step)
    return tuple(ordered)


def horizon_grid(
    scale_name: str,
    reference_horizon: int | None = None,
    *,
    grid_scale: float = 1.0,
) -> tuple[int, ...]:
    """Ordered horizons for ``scale_name``, with H3 optionally set from the saved coverage horizon."""

    if scale_name not in DEFAULT_HORIZON_GRID:
        raise ValueError(f"unknown scale {scale_name!r}")
    scale = float(grid_scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("grid_scale must be positive")
    grid = [max(1, int(round(value * scale))) for value in DEFAULT_HORIZON_GRID[scale_name]]
    if reference_horizon is not None:
        grid[REFERENCE_HORIZON_INDEX] = max(1, int(round(int(reference_horizon) * scale)))
    return _unique_increasing_horizons(grid)


def reference_horizon(
    scale_name: str,
    coverage_horizon: int,
    *,
    grid_scale: float = 1.0,
) -> int:
    """The horizon used for five-class comparison against version 1.1.4."""

    return horizon_grid(scale_name, coverage_horizon, grid_scale=grid_scale)[REFERENCE_HORIZON_INDEX]