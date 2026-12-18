"""Multi-horizon swing confirmation probability models (experiments 1.1.6-A/B/C)."""

from ml.swing_classifier.multi_horizon.config import DEFAULT_HORIZON_GRID, horizon_grid
from ml.swing_classifier.multi_horizon.distribution import enforce_monotonic, hazard_to_distribution
from ml.swing_classifier.multi_horizon.labels import build_horizon_target
from ml.swing_classifier.multi_horizon.fit import fit_multi_horizon_for_scale

__all__ = [
    "DEFAULT_HORIZON_GRID",
    "build_horizon_target",
    "enforce_monotonic",
    "fit_multi_horizon_for_scale",
    "hazard_to_distribution",
    "horizon_grid",
]