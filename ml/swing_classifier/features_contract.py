"""Feature column contract for swing-classifier experiments."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Protocol

from ml.swing_classifier.features import MATURITY_COLUMNS, REGIME_COLUMNS
from ml.swing_classifier.calibrate import SwingError
from ml.trend_scanner import PIPELINE_FEATURE_COLUMNS
from structure.active_development import ACTIVE_DEVELOPMENT_COLUMNS
from ml.swing_classifier.swing_history import SWING_HISTORY_COLUMNS as _SWING_HISTORY_COLUMNS
from ml.swing_classifier.multi_scale_context import MULTI_SCALE_COLUMNS as _MULTI_SCALE_COLUMNS


class FeatureFlagParams(Protocol):
    active_development: bool
    maturity_features: bool
    swing_history_features: bool
    multi_scale_context: bool
    multi_horizon_event: bool


def default_feature_flags() -> SimpleNamespace:
    """Mirror ``SwingParams()`` feature toggles for the production default vector."""

    return SimpleNamespace(
        active_development=True,
        maturity_features=True,
        swing_history_features=False,
        multi_scale_context=False,
        multi_horizon_event=False,
    )

# Confirmed-structure columns shared by every experiment (through attach_scale).
BASE_SCALE_COLUMNS = (
    "structure_side",
    "structure_persistence",
    "structure_strength",
    "structure_bos",
    "structure_choch",
    "structure_retracement",
    "has_swing",
    "last_direction",
    "bars_since_swing",
    "leg_atr",
    "support_dist",
    "resistance_dist",
    "last_hh",
    "last_hl",
    "last_lh",
    "last_ll",
    "last_eh",
    "last_el",
)

SWING_HISTORY_COLUMNS: tuple[str, ...] = _SWING_HISTORY_COLUMNS

MULTI_SCALE_COLUMNS: tuple[str, ...] = _MULTI_SCALE_COLUMNS

# Reserved for 1.1.6+.
MULTI_HORIZON_COLUMNS: tuple[str, ...] = ()


def classifier_feature_columns(params: FeatureFlagParams) -> tuple[str, ...]:
    """Ordered training/inference columns for ``params``."""

    pieces: list[str] = list(PIPELINE_FEATURE_COLUMNS)
    pieces.extend(BASE_SCALE_COLUMNS)
    if params.active_development:
        pieces.extend(ACTIVE_DEVELOPMENT_COLUMNS)
    if params.swing_history_features:
        pieces.extend(SWING_HISTORY_COLUMNS)
    if params.multi_scale_context:
        pieces.extend(MULTI_SCALE_COLUMNS)
    if params.multi_horizon_event:
        pieces.extend(MULTI_HORIZON_COLUMNS)
    pieces.extend(REGIME_COLUMNS)
    if params.maturity_features:
        pieces.extend(MATURITY_COLUMNS)
    return tuple(pieces)


def assert_experiment_ready(params: FeatureFlagParams) -> None:
    """Refuse training when a flag is on but its feature module is not wired yet."""

    if params.swing_history_features and not SWING_HISTORY_COLUMNS:
        raise SwingError(
            "swing_history_features is enabled but swing-history columns are not implemented; "
            "use experiment 1.1.2 or disable swing_history_features"
        )
    if params.multi_scale_context and not MULTI_SCALE_COLUMNS:
        raise SwingError(
            "multi_scale_context is enabled but cross-scale columns are not implemented; "
            "use experiment 1.1.3 or disable multi_scale_context"
        )
    if params.multi_horizon_event and getattr(params, "multi_horizon_variant", "A") == "B":
        from ml.swing_classifier.multi_horizon.dataset import SHARED_HORIZON_FEATURE_COLUMNS

        if not SHARED_HORIZON_FEATURE_COLUMNS:
            raise SwingError("multi_horizon_variant B requires shared horizon feature columns")


DEFAULT_FEATURE_COLUMNS = classifier_feature_columns(default_feature_flags())