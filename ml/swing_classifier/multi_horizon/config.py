"""Horizon grids for multi-horizon event probability experiments."""

from __future__ import annotations

# H1–H4 per scale; H3 is replaced at training time by the coverage horizon when provided.
DEFAULT_HORIZON_GRID: dict[str, tuple[int, int, int, int]] = {
    "micro": (3, 6, 9, 15),
    "intermediate": (12, 24, 47, 72),
    "major": (48, 96, 197, 288),
}

REFERENCE_HORIZON_INDEX = 2  # H3 — matches legacy single-horizon evaluation


def horizon_grid(scale_name: str, reference_horizon: int | None = None) -> tuple[int, ...]:
    """Ordered horizons for ``scale_name``, with H3 optionally set from the saved coverage horizon."""

    if scale_name not in DEFAULT_HORIZON_GRID:
        raise ValueError(f"unknown scale {scale_name!r}")
    grid = list(DEFAULT_HORIZON_GRID[scale_name])
    if reference_horizon is not None:
        grid[REFERENCE_HORIZON_INDEX] = max(1, int(reference_horizon))
    return tuple(grid)


def reference_horizon(scale_name: str, coverage_horizon: int) -> int:
    """The horizon used for five-class comparison against version 1.1.4."""

    return horizon_grid(scale_name, coverage_horizon)[REFERENCE_HORIZON_INDEX]