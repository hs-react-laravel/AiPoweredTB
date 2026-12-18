"""Binary event (swing vs no swing) classifier helpers."""

from __future__ import annotations

import numpy as np

from ml.swing_classifier.calibrate import CLASSES
from ml.swing_classifier.hierarchical import event_label_index

VALID_EVENT_LABELS = frozenset(CLASSES)


def event_targets(label_names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``1`` when a named swing confirms inside the horizon, else ``0``.

    Rows outside ``VALID_EVENT_LABELS`` are excluded via the mask.
    """

    encoded, mask = event_label_index(label_names)
    if not mask.all():
        unknown = set(np.asarray(label_names, dtype=object)[~mask])
        raise ValueError(f"labels outside the event training set: {unknown}")
    return encoded, mask


def default_event_params(scale_name: str, *, seed: int = 7) -> dict:
    """Starting LightGBM settings for the event head."""

    leaves = {"micro": 15, "intermediate": 15, "major": 11}.get(scale_name, 15)
    depth = {"micro": 5, "intermediate": 5, "major": 4}.get(scale_name, 5)
    child = {"micro": 30, "intermediate": 40, "major": 50}.get(scale_name, 30)
    rounds = {"micro": 800, "intermediate": 800, "major": 600}.get(scale_name, 800)
    return {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.03,
        "num_leaves": leaves,
        "max_depth": depth,
        "min_child_samples": child,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "seed": seed,
        "bagging_seed": seed,
        "feature_fraction_seed": seed,
        "verbosity": -1,
        "force_col_wise": True,
        "num_threads": 0,
        "_n_estimators": rounds,
    }