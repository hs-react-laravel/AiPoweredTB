import numpy as np

from ml.swing_classifier.multi_horizon.config import horizon_grid


def test_horizon_grid_scale_produces_unique_increasing_values():
    grid = horizon_grid("micro", 9, grid_scale=0.65)
    assert len(grid) == 4
    assert grid == tuple(sorted(grid))
    assert len(set(grid)) == len(grid)


def test_scaled_grid_duplicate_reference_is_separated():
    # H3 replacement can collide with another grid point before dedupe.
    grid = horizon_grid("intermediate", 47, grid_scale=0.65)
    assert all(grid[index] < grid[index + 1] for index in range(len(grid) - 1))


def test_reference_horizon_matches_scaled_grid_h3():
    from ml.swing_classifier.multi_horizon.config import REFERENCE_HORIZON_INDEX, reference_horizon

    scale = 0.65
    coverage = 47
    grid = horizon_grid("intermediate", coverage, grid_scale=scale)
    ref_h = reference_horizon("intermediate", coverage, grid_scale=scale)
    assert grid[REFERENCE_HORIZON_INDEX] == ref_h