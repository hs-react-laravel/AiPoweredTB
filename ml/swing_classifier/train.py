"""Train a LightGBM classifier for the next significant swing.

The label at bar ``t`` is the relation of the next swing that confirms
strictly after ``t``, when that confirmation lands inside the coverage
horizon. The horizon is a quantile of those distances on the training
prefix, using only swings that also confirm inside the prefix. A window
that finishes with no such swing is ``no_swing``. A window that runs off
the end of the series is dropped, because the absence is not yet known.

Each ATR scale gets its own classifier. Sample weights are inverse class
frequency. Temperature scaling and the alternating-swing mask are fit
without the test block. The test score is the probability skill against
the training transition table conditioned on the last confirmed relation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd

from data.availability import format_utc
from feature_store import FeatureStore

MS_PER_DAY = 24 * 60 * 60 * 1000
from features.indicators import atr as wilder_atr
from features.pipeline import FeaturePipeline
from features.spec import FeatureParams, spec_version
from ml.swing_classifier.calibrate import (
    CLASSES,
    CLASS_INDEX,
    NAMED_RELATIONS,
    SwingError,
    apply_temperature,
    class_weights,
    fit_temperature,
    legal_label_mask,
    legal_mask,
)
from ml.swing_classifier.evaluate import (
    brier_score,
    classification_metrics,
    event_transitions,
    expected_calibration_error,
    fit_transition_baseline,
    log_loss,
    probability_skill,
)
from ml.swing_classifier.features import add_maturity_features, attach_regime_columns, regime_matrix
from ml.swing_classifier.features_contract import (
    BASE_SCALE_COLUMNS,
    assert_experiment_ready,
    classifier_feature_columns,
)
from ml.swing_classifier.event_classifier import default_event_params
from ml.swing_classifier.hierarchical import (
    binary_two_column,
    blend_probabilities,
    combine_hierarchical,
    combine_probabilities,
    event_label_index,
    hierarchical_probabilities_v2,
    shape_label_index,
)
from ml.swing_classifier.hierarchical_evaluate import evaluate_hierarchical_block
from ml.swing_classifier.direction_classifier import direction_family_label_index
from ml.swing_classifier.relation_classifier import (
    relation_higher_label_index,
    relation_side_masks,
)
from ml.swing_classifier.hierarchical import hierarchical_probabilities_staged
from ml.swing_classifier.threshold import (
    decisions_with_event_threshold,
    decisions_with_no_swing_threshold,
    select_event_threshold,
    select_no_swing_threshold,
)
from ml.swing_classifier.features_contract import DEFAULT_FEATURE_COLUMNS
from ml.swing_classifier.predict import FEATURE_COLUMNS, SWING_NAME, SWING_VERSION, SwingClassifier
from ml.swing_events import attach_prediction_sampling, event_config_from_swing_params, prediction_sample_mask
from structure.classifier import swing_relation
from structure.active_development import ACTIVE_DEVELOPMENT_COLUMNS, active_development_columns
from ml.swing_classifier.swing_history import SWING_HISTORY_COLUMNS, swing_history_from_swings
from ml.swing_classifier.multi_scale_context import ScaleRuntime, attach_multi_scale_context, build_scale_runtimes
from structure.directional_change import DirectionalChange
from structure.multi_scale import ATR_LENGTH, SCALES
from structure.structure_state import read_structure

SCALE_BY_NAME = {scale.name: scale for scale in SCALES}
DEFAULT_HORIZONS = {"micro": 9, "intermediate": 45, "major": 213}
LABEL_RULE = (
    "The label is the HH, HL, LH, or LL relation of the next confirmed swing when that swing "
    "confirms within the coverage horizon. The horizon is the ceiling of the chosen quantile of "
    "confirmation distances whose swing confirms inside the training prefix. A fully observed "
    "horizon with no named swing is no swing. Rows whose horizon runs past the last bar are dropped. "
    "A training row is kept only when its label end is strictly before the next block."
)


@dataclass(frozen=True)
class WalkForwardSplitBounds:
    """Calendar boundaries for walk-forward training (milliseconds, ``open_time_ms``)."""

    train_start_ms: int
    train_end_ms: int
    cal_end_ms: int
    test_start_ms: int
    test_end_ms: int

    def validate(self) -> None:
        ordered = (
            self.train_start_ms,
            self.train_end_ms,
            self.cal_end_ms,
            self.test_start_ms,
            self.test_end_ms,
        )
        if not all(isinstance(value, (int, np.integer)) for value in ordered):
            raise SwingError("walk-forward split bounds must be integer milliseconds")
        if not ordered[0] < ordered[1] <= ordered[2] <= ordered[3] < ordered[4]:
            raise SwingError("walk-forward split bounds must satisfy train_start < train_end <= cal_end <= test_start < test_end")


@dataclass(frozen=True)
class SwingParams:
    """Scales, the coverage horizon, the purged split, and the trees."""

    scales: tuple[str, ...] = ("micro", "intermediate", "major")
    coverage_quantile: float = 0.90
    train_fraction: float = 0.70
    calibration_fraction: float = 0.15
    validation_fraction: float = 0.15
    n_estimators: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 80
    early_stopping_rounds: int = 40
    max_class_weight: float = 10.0
    seed: int = 7
    regime_path: str | None = "models/regime_detector"
    hierarchical: bool = True
    event_sampling: bool = True
    retracement_threshold: float = 0.50
    max_refresh_bars: int | None = None
    experiment_id: str | None = None
    active_development: bool = True
    maturity_features: bool = True
    swing_history_features: bool = False
    multi_scale_context: bool = False
    multi_horizon_event: bool = False
    multi_horizon_variant: str = "A"
    multi_horizon_calibration: str = "monotonic"
    multi_horizon_diagnostics: bool = False
    multi_horizon_integration_report: bool = False
    hierarchical_variant: str = "legacy"
    event_head_class_weight: bool = True
    direction_head_class_weight: bool = True
    horizon_grid_scale: float = 1.0
    staged_head_calibration: str = "none"
    walk_forward_split: WalkForwardSplitBounds | None = None

    def validate(self) -> None:
        if self.walk_forward_split is not None:
            self.walk_forward_split.validate()
        if not self.scales or any(name not in SCALE_BY_NAME for name in self.scales):
            known = ", ".join(scale.name for scale in SCALES)
            raise SwingError(f"scales must be chosen from {known}")
        if len(set(self.scales)) != len(self.scales):
            raise SwingError("scales must be unique")
        if not np.isfinite(self.coverage_quantile) or not 0 < self.coverage_quantile < 1:
            raise SwingError("coverage_quantile must be strictly between 0 and 1")
        if not np.isfinite(self.validation_fraction) or not 0 < self.validation_fraction < 0.5:
            raise SwingError("validation_fraction must be between 0 and 0.5")
        fractions = (self.train_fraction, self.calibration_fraction)
        if any(not np.isfinite(value) or value <= 0 for value in fractions):
            raise SwingError("train and calibration fractions must be positive")
        if self.train_fraction + self.calibration_fraction >= 1:
            raise SwingError("train and calibration fractions must leave a test block")
        integers = {
            "n_estimators": self.n_estimators,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "early_stopping_rounds": self.early_stopping_rounds,
            "seed": self.seed,
        }
        for name, value in integers.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise SwingError(f"{name} must be a positive integer")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise SwingError("learning_rate must be positive")
        if not np.isfinite(self.max_class_weight) or self.max_class_weight < 1:
            raise SwingError("max_class_weight must be at least 1")
        if not 0.0 < self.retracement_threshold <= 1.0:
            raise SwingError("retracement_threshold must be in (0, 1]")
        if self.max_refresh_bars is not None and (
            isinstance(self.max_refresh_bars, bool)
            or not isinstance(self.max_refresh_bars, int)
            or self.max_refresh_bars < 1
        ):
            raise SwingError("max_refresh_bars must be a positive integer when set")
        if self.hierarchical_variant not in ("legacy", "A", "B", "C", "D"):
            raise SwingError("hierarchical_variant must be legacy, A, B, C, or D")
        if self.multi_horizon_variant not in ("A", "B", "C"):
            raise SwingError("multi_horizon_variant must be A, B, or C")
        if self.multi_horizon_calibration not in ("monotonic", "none", "platt", "isotonic", "hazard"):
            raise SwingError("multi_horizon_calibration must be monotonic, none, platt, isotonic, or hazard")
        if self.multi_horizon_calibration == "hazard" and self.multi_horizon_variant != "C":
            raise SwingError("multi_horizon_calibration hazard requires multi_horizon_variant C")
        if not np.isfinite(self.horizon_grid_scale) or self.horizon_grid_scale <= 0:
            raise SwingError("horizon_grid_scale must be positive")
        if self.staged_head_calibration not in ("none", "platt", "isotonic"):
            raise SwingError("staged_head_calibration must be none, platt, or isotonic")

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["scales"] = list(self.scales)
        return payload

    def boost_settings(self, scale_name: str) -> dict[str, float | int]:
        """Scale-specific LightGBM capacity defaults."""

        base = {
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
        }
        tuned: dict[str, dict[str, float | int]] = {
            "micro": {"learning_rate": self.learning_rate, "num_leaves": 47, "min_child_samples": 60},
            "intermediate": {"learning_rate": max(self.learning_rate * 0.9, 0.03), "num_leaves": 31, "min_child_samples": 80},
            "major": {"learning_rate": max(self.learning_rate * 0.8, 0.025), "num_leaves": 23, "min_child_samples": 120},
        }
        if scale_name in tuned:
            base.update(tuned[scale_name])
        return base

    @classmethod
    def from_dict(cls, payload: dict) -> SwingParams:
        data = dict(payload)
        data["scales"] = tuple(str(name) for name in data["scales"])
        if "regime_path" not in data:
            data["regime_path"] = None
        if "hierarchical" not in data:
            data["hierarchical"] = False
        if "event_sampling" not in data:
            data["event_sampling"] = True
        if "retracement_threshold" not in data:
            data["retracement_threshold"] = 0.50
        if "max_refresh_bars" not in data:
            data["max_refresh_bars"] = None
        if "experiment_id" not in data:
            data["experiment_id"] = None
        for flag in (
            "active_development",
            "maturity_features",
            "swing_history_features",
            "multi_scale_context",
            "multi_horizon_event",
        ):
            if flag not in data:
                data[flag] = cls.__dataclass_fields__[flag].default
        if "multi_horizon_variant" not in data:
            data["multi_horizon_variant"] = "A"
        if "multi_horizon_calibration" not in data:
            data["multi_horizon_calibration"] = "monotonic"
        if "multi_horizon_diagnostics" not in data:
            data["multi_horizon_diagnostics"] = False
        if "multi_horizon_integration_report" not in data:
            data["multi_horizon_integration_report"] = False
        if "hierarchical_variant" not in data:
            data["hierarchical_variant"] = "legacy"
        if "event_head_class_weight" not in data:
            data["event_head_class_weight"] = True
        if "direction_head_class_weight" not in data:
            data["direction_head_class_weight"] = True
        if "horizon_grid_scale" not in data:
            data["horizon_grid_scale"] = 1.0
        if "staged_head_calibration" not in data:
            data["staged_head_calibration"] = "none"
        data.pop("walk_forward_split", None)
        params = cls(**data)
        params.validate()
        return params


@dataclass(frozen=True)
class SwingClock:
    """Point-in-time swing state, plus the forward confirmation used only as a label."""

    relations: np.ndarray
    confirms: np.ndarray
    last_relation: np.ndarray
    last_direction: np.ndarray
    bars_since: np.ndarray
    has_swing: np.ndarray
    leg_atr: np.ndarray
    next_type: np.ndarray
    next_confirm: np.ndarray


def recent_candles(candles: pd.DataFrame, days: int) -> pd.DataFrame:
    """Keep candles strictly after ``latest - days`` calendar days."""

    if days <= 0:
        raise SwingError("--days must be positive")
    frame = candles.sort_values("open_time_ms").reset_index(drop=True)
    if frame.empty:
        raise SwingError("no candles to window")
    latest = int(frame["open_time_ms"].max())
    start_ms = latest - days * MS_PER_DAY
    selected = frame.loc[frame["open_time_ms"] > start_ms].reset_index(drop=True)
    if selected.empty:
        raise SwingError("no candles in the selected day window")
    return selected


def train_swing_classifier(
    candles: pd.DataFrame,
    feature_params: FeatureParams | None = None,
    swing_params: SwingParams | None = None,
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
    training_days: int | None = None,
) -> SwingClassifier:
    """Fit one classifier per scale on a purged prefix and score the tail once."""

    feature_params = feature_params or FeatureParams()
    swing_params = swing_params or SwingParams()
    feature_params.validate()
    swing_params.validate()
    assert_experiment_ready(swing_params)
    feature_names = classifier_feature_columns(swing_params)
    ordered = _ordered_candles(candles)
    pipeline = FeaturePipeline(feature_params).generate(ordered)
    ranges = _atr(ordered)
    scale_reports = []
    boosters: dict[str, lgb.Booster] = {}
    temperatures: dict[str, float] = {}
    iterations: dict[str, int] = {}
    horizons: dict[str, int] = {}
    example = None
    regime = regime_matrix(ordered, swing_params.regime_path)
    scale_runtimes: dict[str, ScaleRuntime] | None = None
    if swing_params.multi_scale_context:
        scale_runtimes = build_scale_runtimes(
            ordered,
            ranges,
            swing_clock_fn=swing_clock,
            structure_columns_fn=_structure_columns,
            active_development=swing_params.active_development,
        )
    event_boosters: dict[str, lgb.Booster] = {}
    shape_boosters: dict[str, lgb.Booster] = {}
    event_iterations: dict[str, int] = {}
    shape_iterations: dict[str, int] = {}
    relation_high_boosters: dict[str, lgb.Booster] = {}
    relation_low_boosters: dict[str, lgb.Booster] = {}
    relation_high_iterations: dict[str, int] = {}
    relation_low_iterations: dict[str, int] = {}
    event_thresholds: dict[str, float] = {}
    no_swing_thresholds: dict[str, float] = {}
    hierarchical_temperatures: dict[str, float] = {}
    hierarchical_blend: dict[str, float] = {}
    staged_head_calibrators: dict[str, dict] = {}
    multi_horizon_artifacts: dict[str, dict] = {}
    evaluation_parity: dict[str, dict] = {}
    for name in swing_params.scales:
        runtime = scale_runtimes[name] if scale_runtimes is not None else None
        frame, clock = attach_scale(
            pipeline,
            ordered,
            ranges,
            name,
            regime_probs=regime,
            swing_params=swing_params,
            scale_runtime=runtime,
            scale_runtimes=scale_runtimes,
        )
        trained = _train_scale(name, frame, clock, swing_params, feature_names=feature_names)
        boosters[name] = trained["booster"]
        temperatures[name] = trained["temperature"]
        iterations[name] = trained["iteration"]
        horizons[name] = trained["horizon"]
        if "event_booster" in trained:
            event_boosters[name] = trained["event_booster"]
            if trained.get("shape_booster") is not None:
                shape_boosters[name] = trained["shape_booster"]
                shape_iterations[name] = trained["shape_iteration"]
            if trained.get("relation_high_booster") is not None:
                relation_high_boosters[name] = trained["relation_high_booster"]
                relation_high_iterations[name] = int(trained.get("relation_high_iteration") or 1)
            if trained.get("relation_low_booster") is not None:
                relation_low_boosters[name] = trained["relation_low_booster"]
                relation_low_iterations[name] = int(trained.get("relation_low_iteration") or 1)
            event_iterations[name] = trained["event_iteration"]
            hierarchical_temperatures[name] = trained["hierarchical_temperature"]
            hierarchical_blend[name] = trained["hierarchical_blend"]
            if trained.get("staged_head_calibrators"):
                staged_head_calibrators[name] = trained["staged_head_calibrators"]
        if trained.get("event_threshold") is not None:
            event_thresholds[name] = float(trained["event_threshold"])
        if trained.get("no_swing_threshold") is not None:
            no_swing_thresholds[name] = float(trained["no_swing_threshold"])
        if trained.get("multi_horizon"):
            multi_horizon_artifacts[name] = trained["multi_horizon"]["artifacts"]
        scale_reports.append(trained["report"])
        evaluation_parity[name] = trained["evaluation_parity"]
        if example is None or name == "intermediate":
            example = trained["example"]
    classifier = SwingClassifier(
        feature_params,
        swing_params,
        boosters,
        temperatures=temperatures,
        iterations=iterations,
        horizons=horizons,
        event_boosters=event_boosters,
        shape_boosters=shape_boosters,
        event_iterations=event_iterations,
        shape_iterations=shape_iterations,
        relation_high_boosters=relation_high_boosters,
        relation_low_boosters=relation_low_boosters,
        relation_high_iterations=relation_high_iterations,
        relation_low_iterations=relation_low_iterations,
        event_thresholds=event_thresholds,
        no_swing_thresholds=no_swing_thresholds,
        hierarchical_temperatures=hierarchical_temperatures,
        hierarchical_blend=hierarchical_blend,
        staged_head_calibrators=staged_head_calibrators,
        feature_columns=feature_names,
        multi_horizon_artifacts=multi_horizon_artifacts,
    )
    classifier.evaluation_parity = evaluation_parity
    gate_rows = [
        {
            "scale": scale["name"],
            "log_loss": scale["test"]["log_loss"],
            "baseline_log_loss": scale["test"]["baseline_log_loss"],
            "skill": scale["test"]["skill"],
        }
        for scale in scale_reports
    ]
    passed = all(np.isfinite(row["skill"]) and row["skill"] > 0 for row in gate_rows)
    opens = ordered["open_time_ms"].to_numpy(dtype=np.int64)
    classifier.report = {
        "swing_version": SWING_VERSION,
        "swing_name": SWING_NAME,
        "feature_spec_version": spec_version(feature_params),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": {"rule": LABEL_RULE, "classes": list(CLASSES), "coverage_quantile": swing_params.coverage_quantile},
        "series": {
            "symbol": symbol,
            "timeframe": timeframe,
            "rows": int(len(ordered)),
            "first_open_time_utc": format_utc(int(opens[0])),
            "last_open_time_utc": format_utc(int(opens[-1])),
            **(
                {"training_days": int(training_days)}
                if training_days is not None
                else {}
            ),
        },
        "scales": scale_reports,
        "gate": {"passed": bool(passed), "scales": gate_rows},
        "example": example,
        "class_weighting": "inverse frequency on the fit block",
        "regime_features": "filtered chart-regime probabilities when a detector path is present",
        "maturity_features": "swing age versus horizon, leg size z-score, retracement pressure, exhaustion",
        "hierarchical": "activity and continuation heads blended on the calibration block when enabled",
        "baseline": "training frequency of the next event given the last confirmed relation",
    }
    if swing_params.experiment_id:
        classifier.report["experiment"] = {"id": swing_params.experiment_id}
    classifier.report["feature_flags"] = {
        "active_development": swing_params.active_development,
        "maturity_features": swing_params.maturity_features,
        "swing_history_features": swing_params.swing_history_features,
        "multi_scale_context": swing_params.multi_scale_context,
        "multi_horizon_event": swing_params.multi_horizon_event,
        "multi_horizon_variant": swing_params.multi_horizon_variant,
        "multi_horizon_calibration": swing_params.multi_horizon_calibration,
        "multi_horizon_diagnostics": swing_params.multi_horizon_diagnostics,
        "multi_horizon_integration_report": swing_params.multi_horizon_integration_report,
        "hierarchical": swing_params.hierarchical,
        "event_sampling": swing_params.event_sampling,
    }
    return classifier


def point_in_time(
    candles: pd.DataFrame,
    feature_params: FeatureParams,
    scale_name: str,
    swing_params: SwingParams | None = None,
) -> pd.DataFrame:
    """Feature rows for one scale. Forward swing fields are not columns."""

    params = swing_params or SwingParams()
    return point_in_time_all(candles, feature_params, (scale_name,), swing_params=params)[scale_name]


def point_in_time_all(
    candles: pd.DataFrame,
    feature_params: FeatureParams,
    scales: tuple[str, ...],
    *,
    regime_probs: np.ndarray | None = None,
    swing_params: SwingParams | None = None,
) -> dict[str, pd.DataFrame]:
    """Feature rows for each scale, sharing one pass over the candle features."""

    ordered = _ordered_candles(candles)
    pipeline = FeaturePipeline(feature_params).generate(ordered)
    ranges = _atr(ordered)
    matrix = regime_probs if regime_probs is not None else regime_matrix_if_needed(ordered, None)
    params = swing_params or SwingParams()
    scale_runtimes: dict[str, ScaleRuntime] | None = None
    if params.multi_scale_context:
        scale_runtimes = build_scale_runtimes(
            ordered,
            ranges,
            swing_clock_fn=swing_clock,
            structure_columns_fn=_structure_columns,
            active_development=params.active_development,
        )
    frames = {}
    for name in scales:
        runtime = scale_runtimes[name] if scale_runtimes is not None else None
        frame, _clock = attach_scale(
            pipeline,
            ordered,
            ranges,
            name,
            regime_probs=matrix,
            swing_params=params,
            scale_runtime=runtime,
            scale_runtimes=scale_runtimes,
        )
        if params.maturity_features:
            frame = add_maturity_features(frame, DEFAULT_HORIZONS.get(name, 9))
        frames[name] = frame
    return frames


def regime_matrix_if_needed(candles: pd.DataFrame, regime_path: str | None) -> np.ndarray:
    return regime_matrix(candles, regime_path)


def attach_scale(
    pipeline: pd.DataFrame,
    candles: pd.DataFrame,
    atr: np.ndarray,
    scale_name: str,
    *,
    regime_probs: np.ndarray | None = None,
    swing_params: SwingParams | None = None,
    scale_runtime: ScaleRuntime | None = None,
    scale_runtimes: dict[str, ScaleRuntime] | None = None,
) -> tuple[pd.DataFrame, SwingClock]:
    """Add the structure columns known when each bar closes."""

    if scale_name not in SCALE_BY_NAME:
        raise SwingError(f"unknown scale {scale_name}")
    scale = SCALE_BY_NAME[scale_name]
    if scale_runtime is not None:
        swings = scale_runtime.swings
        states = scale_runtime.states
        clock = scale_runtime.clock
    else:
        swings = DirectionalChange(scale.atr_multiple, scale.name).detect(candles, atr)
        states = read_structure(candles, swings)
        clock = swing_clock(swings, atr)
    count = len(candles)
    if len(pipeline) != count or len(states) != count or clock.last_direction.shape[0] != count:
        raise SwingError("structure rows must stay aligned with the candles")
    params = swing_params or SwingParams()
    frame = pipeline.copy()
    structure = _structure_columns(states, clock, candles["close"].to_numpy(dtype=np.float64), atr)
    for name in BASE_SCALE_COLUMNS:
        if name in structure:
            frame[name] = structure[name]
    if params.active_development:
        active = active_development_columns(
            candles["high"].to_numpy(dtype=np.float64),
            candles["low"].to_numpy(dtype=np.float64),
            candles["close"].to_numpy(dtype=np.float64),
            atr,
            scale.atr_multiple,
        )
        for name in ACTIVE_DEVELOPMENT_COLUMNS:
            frame[name] = active[name]
    if params.swing_history_features:
        history = swing_history_from_swings(count, swings, atr)
        for name in SWING_HISTORY_COLUMNS:
            frame[name] = history[name]
    matrix = regime_probs if regime_probs is not None else regime_matrix(candles, None)
    frame = attach_regime_columns(frame, matrix)
    frame["bar_index"] = np.arange(count, dtype=np.int64)
    frame["last_relation"] = clock.last_relation
    if params.multi_scale_context and scale_runtimes is not None:
        frame = attach_multi_scale_context(frame, candles, atr, scale_runtimes)
    return frame, clock


def swing_clock(swings, atr: np.ndarray) -> SwingClock:
    """Last confirmed swing at each bar, and the next confirmation as a label input."""

    ordered = tuple(sorted(swings, key=lambda swing: (swing.confirm_index, swing.pivot_index, swing.direction)))
    count = int(np.asarray(atr).shape[0])
    relations: list[str] = []
    previous_high: float | None = None
    previous_low: float | None = None
    for swing in ordered:
        if swing.direction == "up":
            relation = swing_relation("up", swing.pivot_price, previous_high)
            previous_high = swing.pivot_price
        elif swing.direction == "down":
            relation = swing_relation("down", swing.pivot_price, previous_low)
            previous_low = swing.pivot_price
        else:
            raise SwingError("a swing direction is up or down")
        relations.append(relation)
    relation_array = np.array(relations, dtype=object)
    confirms = np.array([swing.confirm_index for swing in ordered], dtype=np.int64)
    directions = np.array([swing.direction for swing in ordered], dtype=object)
    magnitudes = np.array([swing.magnitude for swing in ordered], dtype=np.float64)
    bars = np.arange(count, dtype=np.int64)
    last_relation = np.array([""] * count, dtype=object)
    last_direction = np.zeros(count, dtype=np.float64)
    bars_since = np.zeros(count, dtype=np.float64)
    has_swing = np.zeros(count, dtype=np.float64)
    leg_atr = np.zeros(count, dtype=np.float64)
    next_type = np.array([""] * count, dtype=object)
    next_confirm = np.full(count, -1, dtype=np.int64)
    if confirms.size:
        last_pos = np.searchsorted(confirms, bars, side="right") - 1
        next_pos = np.searchsorted(confirms, bars, side="right")
        known = last_pos >= 0
        last_relation[known] = relation_array[last_pos[known]]
        last_direction[known] = np.where(directions[last_pos[known]] == "up", 1.0, -1.0)
        bars_since[known] = (bars[known] - confirms[last_pos[known]]).astype(np.float64)
        has_swing[known] = 1.0
        width = atr[confirms[last_pos[known]]]
        size = magnitudes[last_pos[known]]
        usable = np.isfinite(width) & (width > 0) & np.isfinite(size)
        scaled = np.zeros(int(known.sum()), dtype=np.float64)
        scaled[usable] = size[usable] / width[usable]
        leg_atr[known] = scaled
        coming = next_pos < confirms.size
        next_type[coming] = relation_array[next_pos[coming]]
        next_confirm[coming] = confirms[next_pos[coming]]
    return SwingClock(
        relations=relation_array,
        confirms=confirms,
        last_relation=last_relation,
        last_direction=last_direction,
        bars_since=bars_since,
        has_swing=has_swing,
        leg_atr=leg_atr,
        next_type=next_type,
        next_confirm=next_confirm,
    )


def coverage_horizon(
    bar: np.ndarray,
    next_confirm: np.ndarray,
    next_type: np.ndarray,
    train_end: int,
    quantile: float,
    cap: int,
) -> tuple[int, bool]:
    """Confirmation distance that covers the training quantile, limited by ``cap``."""

    named = np.isin(next_type, NAMED_RELATIONS)
    inside = (bar < train_end) & named & (next_confirm >= 0) & (next_confirm < train_end)
    distance = next_confirm[inside] - bar[inside]
    if distance.size < 5:
        raise SwingError("the training prefix does not contain enough named swings to set a horizon")
    raw = max(1, int(np.ceil(float(np.quantile(distance, quantile)))))
    applied = min(raw, max(1, int(cap)))
    return applied, applied < raw


def assign_event_labels(
    next_type: np.ndarray,
    next_confirm: np.ndarray,
    horizon: int,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Named relation, or no swing, or an empty label when the row is excluded."""

    if horizon < 1:
        raise SwingError("the coverage horizon must be at least one bar")
    bar = np.arange(count, dtype=np.int64)
    label = np.array([""] * count, dtype=object)
    label_end = np.full(count, -1, dtype=np.int64)
    has = next_confirm >= 0
    distance = np.zeros(count, dtype=np.int64)
    distance[has] = next_confirm[has] - bar[has]
    inside = has & (distance >= 1) & (distance <= horizon)
    named = inside & np.isin(next_type, NAMED_RELATIONS)
    observed = (bar + horizon) < count
    quiet = observed & ~inside
    label[named] = next_type[named]
    label[quiet] = "no_swing"
    label_end[named] = next_confirm[named]
    label_end[quiet] = bar[quiet] + horizon
    return label, label_end


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the next-swing classifier on stored candles.")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--market", default="usdm")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)
    parser.add_argument("--output", default="models/swing_classifier")
    parser.add_argument("--regime", default="models/regime_detector")
    parser.add_argument("--no-hierarchical", action="store_true")
    parser.add_argument(
        "--experiment",
        metavar="ID",
        help="Roadmap experiment id (1.1.0 … 1.2.0); see configs/swing_classifier/experiments.json",
    )
    parser.add_argument("--list-experiments", action="store_true", help="Print experiment ids and exit")
    parser.add_argument(
        "--days",
        type=int,
        metavar="N",
        help="Use only the most recent N calendar days of stored candles (e.g. 90, 180, 360, 720)",
    )
    args = parser.parse_args(argv)
    if args.list_experiments:
        from ml.swing_classifier.experiments import list_experiments

        print(list_experiments())
        return
    store = FeatureStore(args.root)
    candles = store.read(args.exchange, args.market, args.symbol, args.timeframe)
    if candles.empty:
        raise SwingError(f"no candles stored for {args.symbol} {args.timeframe}")
    training_days = args.days
    experiment_id = args.experiment
    if experiment_id is None:
        import os

        experiment_id = os.environ.get("SWING_CLASSIFIER_EXPERIMENT")
    if experiment_id:
        from ml.swing_classifier.experiments import default_output_dir, train_experiment

        classifier = train_experiment(
            experiment_id,
            candles,
            symbol=args.symbol,
            timeframe=args.timeframe,
            regime_path=args.regime,
            training_days=training_days,
        )
        output = args.output
        if output == "models/swing_classifier":
            output = str(default_output_dir(experiment_id))
    else:
        if training_days is not None:
            candles = recent_candles(candles, training_days)
            print(
                f"training window: last {training_days} days, "
                f"{len(candles):,} bars "
                f"({format_utc(int(candles['open_time_ms'].iloc[0]))} .. "
                f"{format_utc(int(candles['open_time_ms'].iloc[-1]))})"
            )
        swing_params = SwingParams(
            regime_path=args.regime,
            hierarchical=not args.no_hierarchical,
        )
        classifier = train_swing_classifier(
            candles,
            swing_params=swing_params,
            symbol=args.symbol,
            timeframe=args.timeframe,
            training_days=training_days,
        )
        output = args.output
    path = classifier.save(output)
    gate = classifier.report["gate"]
    print(f"saved {path} | gate {'pass' if gate['passed'] else 'fail'}")
    for row in gate["scales"]:
        print(
            f"{row['scale']}: log loss {row['log_loss']:.4f} "
            f"baseline {row['baseline_log_loss']:.4f} skill {row['skill']:.4f}"
        )


def _train_scale(
    name: str,
    frame: pd.DataFrame,
    clock: SwingClock,
    params: SwingParams,
    *,
    feature_names: tuple[str, ...],
) -> dict:
    count = len(frame)
    open_time_ms = frame["open_time_ms"].to_numpy(dtype=np.int64)
    train_start, train_end, cal_end, test_end_bar, cap = _resolve_split_boundaries(open_time_ms, count, params)
    horizon, capped = coverage_horizon(
        frame["bar_index"].to_numpy(dtype=np.int64),
        clock.next_confirm,
        clock.next_type,
        train_end,
        params.coverage_quantile,
        cap,
    )
    label, label_end = assign_event_labels(clock.next_type, clock.next_confirm, horizon, count)
    if params.maturity_features:
        frame = add_maturity_features(frame, horizon)
    ready = np.isfinite(frame.loc[:, list(feature_names)].to_numpy(dtype=np.float64)).all(axis=1)
    label = np.array(label, dtype=object, copy=True)
    label[~ready] = ""
    labeled = frame.copy()
    labeled["label"] = label
    labeled["label_end"] = label_end
    labeled["ready"] = ready & (labeled["has_swing"].to_numpy(dtype=np.float64) >= 0.5)
    labeled = attach_prediction_sampling(
        labeled,
        event_config_from_swing_params(params, horizon),
    )
    masks = _block_masks(
        labeled["bar_index"].to_numpy(dtype=np.int64),
        label,
        label_end,
        train_end,
        cal_end,
        params.validation_fraction,
        train_start=train_start,
        test_end_bar=test_end_bar if params.walk_forward_split is not None else None,
    )
    sample = prediction_sample_mask(labeled)
    for block_name in masks:
        masks[block_name] = masks[block_name] & sample
    _require_block(labeled, masks["fit"], f"{name} fit", feature_names)
    _require_block(labeled, masks["validation"], f"{name} validation", feature_names)
    _require_block(labeled, masks["calibration"], f"{name} calibration", feature_names)
    _require_block(labeled, masks["test"], f"{name} test", feature_names)
    for block_name in ("fit", "validation", "calibration", "test"):
        block = labeled.loc[masks[block_name]]
        legal = legal_label_mask(block["label"].to_numpy(dtype=object), block["last_direction"].to_numpy(dtype=np.float64))
        if not legal.all():
            raise SwingError(f"{name} {block_name} has a label the last swing cannot be followed by")
    y_fit = _encode(labeled.loc[masks["fit"], "label"])
    y_validation = _encode(labeled.loc[masks["validation"], "label"])
    y_calibration = _encode(labeled.loc[masks["calibration"], "label"])
    y_test = _encode(labeled.loc[masks["test"], "label"])
    x_fit = _matrix(labeled.loc[masks["fit"]], feature_names)
    x_validation = _matrix(labeled.loc[masks["validation"]], feature_names)
    x_calibration = _matrix(labeled.loc[masks["calibration"]], feature_names)
    x_test = _matrix(labeled.loc[masks["test"]], feature_names)
    weights = class_weights(y_fit, n_class=len(CLASSES), cap=params.max_class_weight)
    booster = _fit_booster(
        x_fit, y_fit, x_validation, y_validation, params, weights, scale_name=name, feature_names=feature_names
    )
    iteration = _best_iteration(booster, params.n_estimators)
    hierarchical_payload: dict = {}
    event_threshold: float | None = None
    no_swing_threshold: float | None = None
    if params.hierarchical and params.hierarchical_variant != "A":
        hierarchical_payload = _fit_hierarchical_heads(
            labeled,
            masks,
            params,
            scale_name=name,
            feature_names=feature_names,
        )
    raw_calibration = np.asarray(booster.predict(x_calibration, num_iteration=iteration), dtype=np.float64)
    calibration_direction = labeled.loc[masks["calibration"], "last_direction"].to_numpy(dtype=np.float64)
    validation_direction = labeled.loc[masks["validation"], "last_direction"].to_numpy(dtype=np.float64)
    temperature = fit_temperature(raw_calibration, y_calibration, calibration_direction)
    flat_calibration = legal_mask(apply_temperature(raw_calibration, temperature), calibration_direction)
    if params.hierarchical and params.hierarchical_variant == "A":
        event_threshold = select_event_threshold(flat_calibration, y_calibration)
    blend_weight = 0.0
    if hierarchical_payload:
        blend_weight = _select_hierarchical_blend(
            y_calibration,
            calibration_direction,
            flat_calibration,
            hierarchical_payload["calibration_probabilities"],
        )
        hierarchical_payload["hierarchical_blend"] = blend_weight
    test_direction = labeled.loc[masks["test"], "last_direction"].to_numpy(dtype=np.float64)
    test_relation = labeled.loc[masks["test"], "last_relation"].to_numpy(dtype=object)
    raw_test = np.asarray(booster.predict(x_test, num_iteration=iteration), dtype=np.float64)
    scaled_test = apply_temperature(raw_test, temperature)
    flat_test = legal_mask(scaled_test, test_direction)
    final_test = flat_test
    if not hierarchical_payload:
        raw_validation = np.asarray(booster.predict(x_validation, num_iteration=iteration), dtype=np.float64)
        flat_validation = legal_mask(apply_temperature(raw_validation, temperature), validation_direction)
        no_swing_threshold = select_no_swing_threshold(flat_validation, y_validation)
    if hierarchical_payload:
        hierarchical_calibration = hierarchical_payload["calibration_probabilities"]
        hierarchical_temperature = fit_temperature(
            hierarchical_calibration,
            y_calibration,
            calibration_direction,
        )
        hierarchical_test = legal_mask(
            apply_temperature(hierarchical_payload["test_probabilities"], hierarchical_temperature),
            test_direction,
        )
        final_test = blend_probabilities(flat_test, hierarchical_test, blend_weight)
        hierarchical_payload["hierarchical_temperature"] = hierarchical_temperature
        raw_validation = np.asarray(booster.predict(x_validation, num_iteration=iteration), dtype=np.float64)
        flat_validation = legal_mask(apply_temperature(raw_validation, temperature), validation_direction)
        hier_validation = legal_mask(
            apply_temperature(hierarchical_payload["validation_probabilities"], hierarchical_temperature),
            validation_direction,
        )
        final_validation = blend_probabilities(flat_validation, hier_validation, blend_weight)
        no_swing_threshold = select_no_swing_threshold(final_validation, y_validation)
        event_positive_cal = np.clip(hierarchical_payload["calibration_event_positive"], 0.0, 1.0)
        event_positive_test = np.clip(hierarchical_payload["test_event_positive"], 0.0, 1.0)
        rel_higher_cal = hierarchical_payload.get("calibration_relation_higher")
        rel_higher_test = hierarchical_payload.get("test_relation_higher")
        rel_higher_y_test, rel_mask_test = relation_higher_label_index(
            labeled.loc[masks["test"], "label"].to_numpy(dtype=object)
        )
        direction_high_test = hierarchical_payload.get("test_direction_high")
        direction_y_test, direction_mask_test = direction_family_label_index(
            labeled.loc[masks["test"], "label"].to_numpy(dtype=object)
        )
        hierarchical_payload["hierarchical_metrics"] = evaluate_hierarchical_block(
            y_test,
            final_test,
            event_proba_positive=event_positive_test,
            relation_higher_prob=rel_higher_test if direction_high_test is None else None,
            relation_y_higher=rel_higher_y_test if direction_high_test is None else None,
            relation_mask=rel_mask_test if direction_high_test is None else None,
            direction_high_prob=direction_high_test,
            direction_y_high=direction_y_test,
            direction_mask=direction_mask_test,
        )
    baseline = fit_transition_baseline(
        labeled.loc[masks["train"], "last_relation"].to_numpy(dtype=object),
        labeled.loc[masks["train"], "last_direction"].to_numpy(dtype=np.float64),
        labeled.loc[masks["train"], "label"].to_numpy(dtype=object),
    )
    baseline_test = baseline.predict(test_relation, test_direction)
    model_loss = log_loss(y_test, final_test)
    baseline_loss = log_loss(y_test, baseline_test)
    predicted = np.argmax(final_test, axis=1)
    baseline_predicted = np.argmax(baseline_test, axis=1)
    model_metrics = classification_metrics(y_test, predicted)
    baseline_metrics = classification_metrics(y_test, baseline_predicted)
    raw_metrics = _probability_row(y_test, raw_test)
    temperature_metrics = _probability_row(y_test, scaled_test)
    final_metrics = _probability_row(y_test, final_test)
    ece_raw, _ = expected_calibration_error(raw_test, y_test)
    ece_temperature, _ = expected_calibration_error(scaled_test, y_test)
    ece_final, _ = expected_calibration_error(final_test, y_test)
    pair = clock.confirms[1:] < train_end
    transitions = event_transitions(clock.relations[:-1][pair], clock.relations[1:][pair])
    test_block = labeled.loc[masks["test"]]
    scale = SCALE_BY_NAME[name]
    report = {
        "name": name,
        "purpose": scale.purpose,
        "atr_multiple": scale.atr_multiple,
        "horizon": horizon,
        "horizon_capped": bool(capped),
        "coverage_quantile": params.coverage_quantile,
        "weight_cap": params.max_class_weight,
        "iteration": iteration,
        "splits": {
            "fit": _block(labeled.loc[masks["fit"]]),
            "validation": _block(labeled.loc[masks["validation"]]),
            "calibration": _block(labeled.loc[masks["calibration"]]),
            "test": _block(test_block),
            "purged_fit": int(masks["purged_fit"].sum()),
            "purged_train": int(masks["purged_train"].sum()),
            "purged_calibration": int(masks["purged_calibration"].sum()),
        },
        "event_transitions": transitions.tolist(),
        "calibration": {
            "temperature": temperature,
            "log_loss_raw": raw_metrics["log_loss"],
            "brier_raw": raw_metrics["brier"],
            "ece_raw": ece_raw,
            "log_loss_temperature": temperature_metrics["log_loss"],
            "brier_temperature": temperature_metrics["brier"],
            "ece_temperature": ece_temperature,
            "log_loss": final_metrics["log_loss"],
            "brier": final_metrics["brier"],
            "ece": ece_final,
        },
        "test": {
            **model_metrics,
            "log_loss": model_loss,
            "brier": brier_score(y_test, final_test),
            "baseline_log_loss": baseline_loss,
            "baseline_brier": brier_score(y_test, baseline_test),
            "baseline_accuracy": baseline_metrics["accuracy"],
            "baseline_balanced_accuracy": baseline_metrics["balanced_accuracy"],
            "baseline_macro_f1": baseline_metrics["macro_f1"],
            "skill": probability_skill(model_loss, baseline_loss),
        },
        "importance": _importance(booster, iteration, feature_names),
    }
    if hierarchical_payload:
        flat_calibration = legal_mask(apply_temperature(raw_calibration, temperature), calibration_direction)
        blended_calibration = (
            blend_probabilities(flat_calibration, hierarchical_payload["calibration_probabilities"], blend_weight)
            if blend_weight > 0
            else flat_calibration
        )
        architecture = "staged_event_direction" if params.hierarchical_variant == "D" else "hierarchical"
        report["hierarchical"] = {
            "variant": params.hierarchical_variant,
            "architecture": architecture,
            "blend_weight": blend_weight,
            "temperature": float(hierarchical_payload.get("hierarchical_temperature", 1.0)),
            "calibration_log_loss_flat": float(log_loss(y_calibration, flat_calibration)),
            "calibration_log_loss_blended": float(log_loss(y_calibration, blended_calibration)),
        }
        if hierarchical_payload.get("hierarchical_metrics"):
            report["hierarchical_metrics"] = hierarchical_payload["hierarchical_metrics"]
    if event_threshold is not None:
        report["event_threshold"] = float(event_threshold)
        threshold_guess = decisions_with_event_threshold(final_test, event_threshold)
        threshold_metrics = classification_metrics(y_test, threshold_guess)
        report["threshold_policy"] = {
            "event_threshold": float(event_threshold),
            "accuracy": threshold_metrics["accuracy"],
            "balanced_accuracy": threshold_metrics["balanced_accuracy"],
            "macro_f1": threshold_metrics["macro_f1"],
            "no_swing_recall": threshold_metrics["per_class"]["no_swing"]["recall"],
            "no_swing_precision": threshold_metrics["per_class"]["no_swing"]["precision"],
            "coverage": float(np.mean(threshold_guess != CLASS_INDEX["no_swing"])),
        }
    if no_swing_threshold is not None:
        quiet_guess = decisions_with_no_swing_threshold(final_test, no_swing_threshold)
        quiet_metrics = classification_metrics(y_test, quiet_guess)
        report["no_swing_threshold_policy"] = {
            "no_swing_threshold": float(no_swing_threshold),
            "selected_on": "validation",
            "distorts_probabilities": False,
            "accuracy": quiet_metrics["accuracy"],
            "balanced_accuracy": quiet_metrics["balanced_accuracy"],
            "macro_f1": quiet_metrics["macro_f1"],
            "no_swing_recall": quiet_metrics["per_class"]["no_swing"]["recall"],
            "no_swing_precision": quiet_metrics["per_class"]["no_swing"]["precision"],
            "coverage": float(np.mean(quiet_guess != CLASS_INDEX["no_swing"])),
        }
    example = {
        "scale": name,
        "open_time_utc": format_utc(int(test_block["open_time_ms"].iloc[-1])),
        "last_relation": str(test_block["last_relation"].iloc[-1]),
        "probabilities": {class_name: float(final_test[-1, CLASS_INDEX[class_name]]) for class_name in CLASSES},
    }
    multi_horizon_payload: dict = {}
    if params.multi_horizon_event:
        from ml.swing_classifier.multi_horizon.fit import fit_multi_horizon_for_scale

        event_positive_test = None
        if hierarchical_payload and "test_event_positive" in hierarchical_payload:
            event_positive_test = hierarchical_payload["test_event_positive"]
        multi_horizon_payload = fit_multi_horizon_for_scale(
            labeled,
            masks,
            clock,
            params,
            scale_name=name,
            feature_names=feature_names,
            coverage_horizon=horizon,
            series_length=count,
            y_test=y_test,
            five_class_test=final_test,
            hierarchical_event_test=event_positive_test,
        )
        report["multi_horizon"] = multi_horizon_payload["report"]
    from ml.swing_classifier.validation_metrics import attach_scale_validation_metrics

    attach_scale_validation_metrics(
        report,
        y_index=y_test,
        probabilities=final_test,
        predicted=predicted,
        test_frame=test_block,
    )
    payload = {
        "booster": booster,
        "temperature": temperature,
        "iteration": iteration,
        "horizon": horizon,
        "report": report,
        "example": example,
        "evaluation_parity": {
            "bar_index": labeled.loc[masks["test"], "bar_index"].to_numpy(dtype=np.int64),
            "probabilities": np.asarray(final_test, dtype=np.float64).copy(),
        },
    }
    if hierarchical_payload:
        payload.update(
            {
                "event_booster": hierarchical_payload["event_booster"],
                "shape_booster": hierarchical_payload.get("shape_booster"),
                "event_iteration": hierarchical_payload["event_iteration"],
                "shape_iteration": hierarchical_payload.get("shape_iteration"),
                "relation_high_booster": hierarchical_payload.get("relation_high_booster"),
                "relation_low_booster": hierarchical_payload.get("relation_low_booster"),
                "relation_high_iteration": hierarchical_payload.get("relation_high_iteration"),
                "relation_low_iteration": hierarchical_payload.get("relation_low_iteration"),
                "hierarchical_temperature": float(hierarchical_payload.get("hierarchical_temperature", 1.0)),
                "hierarchical_blend": blend_weight,
                "event_threshold": event_threshold,
            }
        )
        if hierarchical_payload.get("staged_architecture"):
            payload["staged_head_calibrators"] = {
                "event": hierarchical_payload.get("staged_event_calibrator"),
                "direction": hierarchical_payload.get("staged_direction_calibrator"),
            }
    elif event_threshold is not None:
        payload["event_threshold"] = event_threshold
    if no_swing_threshold is not None:
        payload["no_swing_threshold"] = no_swing_threshold
    if multi_horizon_payload:
        payload["multi_horizon"] = multi_horizon_payload
    return payload


def _fit_hierarchical_heads(
    labeled: pd.DataFrame,
    masks: dict[str, np.ndarray],
    params: SwingParams,
    *,
    scale_name: str,
    feature_names: tuple[str, ...],
) -> dict:
    variant = params.hierarchical_variant
    if variant == "legacy":
        return _fit_hierarchical_legacy(labeled, masks, params, scale_name=scale_name, feature_names=feature_names)
    if variant == "D":
        return _fit_hierarchical_staged(
            labeled,
            masks,
            params,
            scale_name=scale_name,
            feature_names=feature_names,
        )
    if variant in ("B", "C"):
        return _fit_hierarchical_modern(
            labeled,
            masks,
            params,
            scale_name=scale_name,
            feature_names=feature_names,
            split_relations=variant == "C",
        )
    return {}


def _fit_hierarchical_staged(
    labeled: pd.DataFrame,
    masks: dict[str, np.ndarray],
    params: SwingParams,
    *,
    scale_name: str,
    feature_names: tuple[str, ...],
) -> dict:
    labels = labeled["label"].to_numpy(dtype=object)
    event_fit, _ = event_label_index(labels[masks["fit"]])
    event_validation, _ = event_label_index(labels[masks["validation"]])
    direction_fit, direction_fit_mask = direction_family_label_index(labels[masks["fit"]])
    direction_validation, direction_validation_mask = direction_family_label_index(labels[masks["validation"]])
    x_fit = _matrix(labeled.loc[masks["fit"]], feature_names)
    x_validation = _matrix(labeled.loc[masks["validation"]], feature_names)
    x_calibration = _matrix(labeled.loc[masks["calibration"]], feature_names)
    x_test = _matrix(labeled.loc[masks["test"]], feature_names)
    event_settings = default_event_params(scale_name, seed=params.seed)
    event_rounds = int(event_settings.pop("_n_estimators", 800))
    event_weights = (
        class_weights(event_fit, n_class=2, cap=params.max_class_weight) if params.event_head_class_weight else None
    )
    event_booster = _fit_binary_booster_settings(
        x_fit,
        event_fit,
        x_validation,
        event_validation,
        params,
        event_weights,
        feature_names=feature_names,
        settings=event_settings,
        n_estimators=event_rounds,
    )
    event_iteration = _best_iteration(event_booster, event_rounds)
    event_train_mask_fit = labels[masks["fit"]] != "no_swing"
    event_train_mask_validation = labels[masks["validation"]] != "no_swing"
    direction_fit_mask = direction_fit_mask & event_train_mask_fit
    direction_validation_mask = direction_validation_mask & event_train_mask_validation
    if int(direction_fit_mask.sum()) < 30 or int(direction_validation_mask.sum()) < 10:
        return {}
    direction_weights = (
        class_weights(direction_fit[direction_fit_mask], n_class=2, cap=params.max_class_weight)
        if params.direction_head_class_weight
        else None
    )
    direction_booster = _fit_binary_booster(
        x_fit[direction_fit_mask],
        direction_fit[direction_fit_mask],
        x_validation[direction_validation_mask],
        direction_validation[direction_validation_mask],
        params,
        direction_weights,
        scale_name=scale_name,
        feature_names=feature_names,
    )
    direction_iteration = _best_iteration(direction_booster, params.n_estimators)
    calibration_direction = labeled.loc[masks["calibration"], "last_direction"].to_numpy(dtype=np.float64)
    validation_direction = labeled.loc[masks["validation"], "last_direction"].to_numpy(dtype=np.float64)
    test_direction = labeled.loc[masks["test"], "last_direction"].to_numpy(dtype=np.float64)
    from ml.swing_classifier.binary_calibration import calibrator_to_dict, fit_binary_calibrator

    method = params.staged_head_calibration
    event_calibrator = None
    direction_calibrator = None
    if method != "none":
        raw_event_cal = np.clip(
            np.asarray(event_booster.predict(x_calibration, num_iteration=event_iteration), dtype=np.float64),
            0.0,
            1.0,
        )
        event_y_cal = (labeled.loc[masks["calibration"], "label"].to_numpy(dtype=object) != "no_swing").astype(
            np.int64
        )
        event_calibrator = fit_binary_calibrator(raw_event_cal, event_y_cal, method=method)
        raw_dir_cal = np.clip(
            np.asarray(direction_booster.predict(x_calibration, num_iteration=direction_iteration), dtype=np.float64),
            0.0,
            1.0,
        )
        dir_labels_cal = labeled.loc[masks["calibration"], "label"].to_numpy(dtype=object)
        dir_y_cal, dir_mask_cal = direction_family_label_index(dir_labels_cal)
        if dir_mask_cal.any():
            direction_calibrator = fit_binary_calibrator(
                raw_dir_cal[dir_mask_cal],
                dir_y_cal[dir_mask_cal],
                method=method,
            )
    calibration_probabilities, calibration_event_positive, calibration_direction_high = hierarchical_probabilities_staged(
        event_booster,
        event_iteration,
        direction_booster,
        direction_iteration,
        x_calibration,
        calibration_direction,
        event_calibrator=event_calibrator,
        direction_calibrator=direction_calibrator,
    )
    validation_probabilities, validation_event_positive, validation_direction_high = hierarchical_probabilities_staged(
        event_booster,
        event_iteration,
        direction_booster,
        direction_iteration,
        x_validation,
        validation_direction,
        event_calibrator=event_calibrator,
        direction_calibrator=direction_calibrator,
    )
    test_probabilities, test_event_positive, test_direction_high = hierarchical_probabilities_staged(
        event_booster,
        event_iteration,
        direction_booster,
        direction_iteration,
        x_test,
        test_direction,
        event_calibrator=event_calibrator,
        direction_calibrator=direction_calibrator,
    )
    return {
        "event_booster": event_booster,
        "shape_booster": direction_booster,
        "event_iteration": event_iteration,
        "shape_iteration": direction_iteration,
        "calibration_probabilities": calibration_probabilities,
        "validation_probabilities": validation_probabilities,
        "test_probabilities": test_probabilities,
        "calibration_event_positive": calibration_event_positive,
        "test_event_positive": test_event_positive,
        "calibration_direction_high": calibration_direction_high,
        "test_direction_high": test_direction_high,
        "staged_architecture": True,
        "staged_event_calibrator": calibrator_to_dict(event_calibrator),
        "staged_direction_calibrator": calibrator_to_dict(direction_calibrator),
    }


def _fit_hierarchical_legacy(
    labeled: pd.DataFrame,
    masks: dict[str, np.ndarray],
    params: SwingParams,
    *,
    scale_name: str,
    feature_names: tuple[str, ...],
) -> dict:
    labels = labeled["label"].to_numpy(dtype=object)
    direction = labeled["last_direction"].to_numpy(dtype=np.float64)
    event_fit, _ = event_label_index(labels[masks["fit"]])
    event_validation, _ = event_label_index(labels[masks["validation"]])
    shape_fit, shape_fit_mask = shape_label_index(labels[masks["fit"]], direction[masks["fit"]])
    shape_validation, shape_validation_mask = shape_label_index(
        labels[masks["validation"]], direction[masks["validation"]]
    )
    x_fit = _matrix(labeled.loc[masks["fit"]], feature_names)
    x_validation = _matrix(labeled.loc[masks["validation"]], feature_names)
    x_calibration = _matrix(labeled.loc[masks["calibration"]], feature_names)
    x_test = _matrix(labeled.loc[masks["test"]], feature_names)
    event_weights = class_weights(event_fit, n_class=2, cap=params.max_class_weight)
    event_booster = _fit_binary_booster(
        x_fit,
        event_fit,
        x_validation,
        event_validation,
        params,
        event_weights,
        scale_name=scale_name,
        feature_names=feature_names,
    )
    event_iteration = _best_iteration(event_booster, params.n_estimators)
    if int(shape_fit_mask.sum()) < 30 or int(shape_validation_mask.sum()) < 10:
        return {}
    shape_weights = class_weights(shape_fit[shape_fit_mask], n_class=2, cap=params.max_class_weight)
    shape_booster = _fit_binary_booster(
        x_fit[shape_fit_mask],
        shape_fit[shape_fit_mask],
        x_validation[shape_validation_mask],
        shape_validation[shape_validation_mask],
        params,
        shape_weights,
        scale_name=scale_name,
        feature_names=feature_names,
    )
    shape_iteration = _best_iteration(shape_booster, params.n_estimators)
    calibration_direction = labeled.loc[masks["calibration"], "last_direction"].to_numpy(dtype=np.float64)
    validation_direction = labeled.loc[masks["validation"], "last_direction"].to_numpy(dtype=np.float64)
    test_direction = labeled.loc[masks["test"], "last_direction"].to_numpy(dtype=np.float64)
    calibration_probabilities = _hierarchical_probabilities(
        event_booster,
        shape_booster,
        event_iteration,
        shape_iteration,
        x_calibration,
        calibration_direction,
    )
    validation_probabilities = _hierarchical_probabilities(
        event_booster,
        shape_booster,
        event_iteration,
        shape_iteration,
        x_validation,
        validation_direction,
    )
    test_probabilities = _hierarchical_probabilities(
        event_booster,
        shape_booster,
        event_iteration,
        shape_iteration,
        x_test,
        test_direction,
    )
    return {
        "event_booster": event_booster,
        "shape_booster": shape_booster,
        "event_iteration": event_iteration,
        "shape_iteration": shape_iteration,
        "calibration_probabilities": calibration_probabilities,
        "validation_probabilities": validation_probabilities,
        "test_probabilities": test_probabilities,
    }


def _fit_hierarchical_modern(
    labeled: pd.DataFrame,
    masks: dict[str, np.ndarray],
    params: SwingParams,
    *,
    scale_name: str,
    feature_names: tuple[str, ...],
    split_relations: bool,
) -> dict:
    labels = labeled["label"].to_numpy(dtype=object)
    direction = labeled["last_direction"].to_numpy(dtype=np.float64)
    event_fit, event_fit_mask = event_label_index(labels[masks["fit"]])
    event_validation, event_validation_mask = event_label_index(labels[masks["validation"]])
    relation_fit, relation_fit_mask = relation_higher_label_index(labels[masks["fit"]])
    relation_validation, relation_validation_mask = relation_higher_label_index(labels[masks["validation"]])
    x_fit = _matrix(labeled.loc[masks["fit"]], feature_names)
    x_validation = _matrix(labeled.loc[masks["validation"]], feature_names)
    x_calibration = _matrix(labeled.loc[masks["calibration"]], feature_names)
    x_test = _matrix(labeled.loc[masks["test"]], feature_names)
    event_settings = default_event_params(scale_name, seed=params.seed)
    event_rounds = int(event_settings.pop("_n_estimators", 800))
    event_weights = (
        class_weights(event_fit, n_class=2, cap=params.max_class_weight) if params.event_head_class_weight else None
    )
    event_booster = _fit_binary_booster_settings(
        x_fit,
        event_fit,
        x_validation,
        event_validation,
        params,
        event_weights,
        feature_names=feature_names,
        settings=event_settings,
        n_estimators=event_rounds,
    )
    event_iteration = _best_iteration(event_booster, event_rounds)
    relation_high_booster = None
    relation_low_booster = None
    relation_high_iteration = None
    relation_low_iteration = None
    shape_booster = None
    shape_iteration = None
    after_low_fit, after_high_fit = relation_side_masks(direction[masks["fit"]])
    after_low_validation, after_high_validation = relation_side_masks(direction[masks["validation"]])
    if split_relations:
        high_fit_mask = relation_fit_mask & after_low_fit
        high_validation_mask = relation_validation_mask & after_low_validation
        low_fit_mask = relation_fit_mask & after_high_fit
        low_validation_mask = relation_validation_mask & after_high_validation
        if int(high_fit_mask.sum()) >= 30 and int(high_validation_mask.sum()) >= 10:
            relation_weights = class_weights(relation_fit[high_fit_mask], n_class=2, cap=params.max_class_weight)
            relation_high_booster = _fit_binary_booster(
                x_fit[high_fit_mask],
                relation_fit[high_fit_mask],
                x_validation[high_validation_mask],
                relation_validation[high_validation_mask],
                params,
                relation_weights,
                scale_name=scale_name,
                feature_names=feature_names,
            )
            relation_high_iteration = _best_iteration(relation_high_booster, params.n_estimators)
        if int(low_fit_mask.sum()) >= 30 and int(low_validation_mask.sum()) >= 10:
            relation_weights = class_weights(relation_fit[low_fit_mask], n_class=2, cap=params.max_class_weight)
            relation_low_booster = _fit_binary_booster(
                x_fit[low_fit_mask],
                relation_fit[low_fit_mask],
                x_validation[low_validation_mask],
                relation_validation[low_validation_mask],
                params,
                relation_weights,
                scale_name=scale_name,
                feature_names=feature_names,
            )
            relation_low_iteration = _best_iteration(relation_low_booster, params.n_estimators)
        if relation_high_booster is None and relation_low_booster is None:
            return {}
    else:
        if int(relation_fit_mask.sum()) < 30 or int(relation_validation_mask.sum()) < 10:
            return {}
        relation_weights = class_weights(relation_fit[relation_fit_mask], n_class=2, cap=params.max_class_weight)
        shape_booster = _fit_binary_booster(
            x_fit[relation_fit_mask],
            relation_fit[relation_fit_mask],
            x_validation[relation_validation_mask],
            relation_validation[relation_validation_mask],
            params,
            relation_weights,
            scale_name=scale_name,
            feature_names=feature_names,
        )
        shape_iteration = _best_iteration(shape_booster, params.n_estimators)
    calibration_direction = labeled.loc[masks["calibration"], "last_direction"].to_numpy(dtype=np.float64)
    validation_direction = labeled.loc[masks["validation"], "last_direction"].to_numpy(dtype=np.float64)
    test_direction = labeled.loc[masks["test"], "last_direction"].to_numpy(dtype=np.float64)
    calibration_probabilities, calibration_event_positive, calibration_relation_higher = hierarchical_probabilities_v2(
        event_booster,
        event_iteration,
        shape_booster,
        shape_iteration,
        relation_high_booster,
        relation_high_iteration,
        relation_low_booster,
        relation_low_iteration,
        x_calibration,
        calibration_direction,
        split_relations=split_relations,
    )
    validation_probabilities, validation_event_positive, validation_relation_higher = hierarchical_probabilities_v2(
        event_booster,
        event_iteration,
        shape_booster,
        shape_iteration,
        relation_high_booster,
        relation_high_iteration,
        relation_low_booster,
        relation_low_iteration,
        x_validation,
        validation_direction,
        split_relations=split_relations,
    )
    test_probabilities, test_event_positive, test_relation_higher = hierarchical_probabilities_v2(
        event_booster,
        event_iteration,
        shape_booster,
        shape_iteration,
        relation_high_booster,
        relation_high_iteration,
        relation_low_booster,
        relation_low_iteration,
        x_test,
        test_direction,
        split_relations=split_relations,
    )
    return {
        "event_booster": event_booster,
        "shape_booster": shape_booster,
        "relation_high_booster": relation_high_booster,
        "relation_low_booster": relation_low_booster,
        "event_iteration": event_iteration,
        "shape_iteration": shape_iteration,
        "relation_high_iteration": relation_high_iteration,
        "relation_low_iteration": relation_low_iteration,
        "calibration_probabilities": calibration_probabilities,
        "validation_probabilities": validation_probabilities,
        "test_probabilities": test_probabilities,
        "calibration_event_positive": calibration_event_positive,
        "validation_event_positive": validation_event_positive,
        "test_event_positive": test_event_positive,
        "calibration_relation_higher": calibration_relation_higher,
        "validation_relation_higher": validation_relation_higher,
        "test_relation_higher": test_relation_higher,
    }


def _hierarchical_probabilities(
    event_booster: lgb.Booster,
    shape_booster: lgb.Booster,
    event_iteration: int,
    shape_iteration: int,
    matrix: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    event_raw = binary_two_column(
        np.asarray(event_booster.predict(matrix, num_iteration=event_iteration), dtype=np.float64)
    )
    shape_raw = binary_two_column(
        np.asarray(shape_booster.predict(matrix, num_iteration=shape_iteration), dtype=np.float64)
    )
    combined = combine_hierarchical(event_raw, shape_raw, direction)
    return legal_mask(combined, direction)


def _select_hierarchical_blend(
    y_index: np.ndarray,
    direction: np.ndarray,
    flat_calibration: np.ndarray,
    hierarchical_calibration: np.ndarray,
) -> float:
    candidates = (0.0, 0.25, 0.5, 0.75, 1.0)
    best_weight = 0.0
    best_loss = float("inf")
    for weight in candidates:
        if weight <= 0.0:
            blended = flat_calibration
        elif weight >= 1.0:
            blended = hierarchical_calibration
        else:
            blended = blend_probabilities(flat_calibration, hierarchical_calibration, weight)
        loss = log_loss(y_index, legal_mask(blended, direction))
        if loss < best_loss:
            best_loss = loss
            best_weight = float(weight)
    return best_weight


def _probability_row(y_index: np.ndarray, proba: np.ndarray) -> dict:
    return {"log_loss": log_loss(y_index, proba), "brier": brier_score(y_index, proba)}


def _boundaries(count: int, params: SwingParams) -> tuple[int, int, int]:
    train_end = int(count * params.train_fraction)
    cal_end = int(count * (params.train_fraction + params.calibration_fraction))
    if not 0 < train_end < cal_end < count:
        raise SwingError("the sample is too short for the train, calibration, and test blocks")
    smallest = min(train_end, cal_end - train_end, count - cal_end)
    return train_end, cal_end, max(1, smallest // 2)


def _walk_forward_bar_boundaries(
    open_time_ms: np.ndarray,
    count: int,
    split: WalkForwardSplitBounds,
) -> tuple[int, int, int, int, int]:
    times = np.asarray(open_time_ms, dtype=np.int64)
    train_start = int(np.searchsorted(times, split.train_start_ms, side="left"))
    train_end = int(np.searchsorted(times, split.train_end_ms, side="left"))
    cal_end = int(np.searchsorted(times, split.cal_end_ms, side="left"))
    test_end = int(np.searchsorted(times, split.test_end_ms, side="left"))
    if not 0 <= train_start < train_end <= cal_end <= test_end <= count:
        raise SwingError(
            "walk-forward calendar windows do not align with the candle series "
            f"(train_start={train_start}, train_end={train_end}, cal_end={cal_end}, test_end={test_end}, count={count})"
        )
    smallest = min(train_end - train_start, cal_end - train_end, test_end - cal_end)
    if smallest < 2:
        raise SwingError("walk-forward blocks are too small after aligning to bars")
    return train_start, train_end, cal_end, test_end, max(1, smallest // 2)


def _resolve_split_boundaries(
    open_time_ms: np.ndarray,
    count: int,
    params: SwingParams,
) -> tuple[int, int, int, int, int]:
    if params.walk_forward_split is None:
        train_end, cal_end, cap = _boundaries(count, params)
        return 0, train_end, cal_end, count, cap
    train_start, train_end, cal_end, test_end, cap = _walk_forward_bar_boundaries(
        open_time_ms,
        count,
        params.walk_forward_split,
    )
    return train_start, train_end, cal_end, test_end, cap


def _block_masks(
    bar: np.ndarray,
    label: np.ndarray,
    label_end: np.ndarray,
    train_end: int,
    cal_end: int,
    validation_fraction: float,
    *,
    train_start: int = 0,
    test_end_bar: int | None = None,
) -> dict[str, np.ndarray]:
    labeled = np.asarray(label, dtype=object) != ""
    test_limit = int(test_end_bar) if test_end_bar is not None else np.iinfo(np.int64).max
    train = labeled & (bar >= train_start) & (bar < train_end) & (label_end < train_end)
    calibration = labeled & (bar >= train_end) & (bar < cal_end) & (label_end < cal_end)
    test = labeled & (bar >= cal_end) & (bar < test_limit) & (label_end < test_limit)
    train_bars = np.sort(bar[train])
    if train_bars.size < 2:
        raise SwingError("the purged training prefix does not contain two labeled bars")
    cut = int(train_bars.size * (1.0 - validation_fraction))
    cut = min(max(cut, 1), train_bars.size - 1)
    val_start = int(train_bars[cut])
    fit = train & (label_end < val_start)
    validation = train & (bar >= val_start)
    return {
        "train": train,
        "fit": fit,
        "validation": validation,
        "calibration": calibration,
        "test": test,
        "purged_fit": train & (bar < val_start) & (label_end >= val_start),
        "purged_train": labeled & (bar < train_end) & (label_end >= train_end),
        "purged_calibration": labeled & (bar >= train_end) & (bar < cal_end) & (label_end >= cal_end),
    }


def _structure_columns(states, clock: SwingClock, close: np.ndarray, atr: np.ndarray) -> dict[str, np.ndarray]:
    count = clock.last_direction.shape[0]
    side = np.zeros(count, dtype=np.float64)
    persistence = np.zeros(count, dtype=np.float64)
    strength = np.zeros(count, dtype=np.float64)
    bos = np.zeros(count, dtype=np.float64)
    choch = np.zeros(count, dtype=np.float64)
    retracement = np.zeros(count, dtype=np.float64)
    support_dist = np.zeros(count, dtype=np.float64)
    resistance_dist = np.zeros(count, dtype=np.float64)
    for state in states:
        index = state.index
        side[index] = 1.0 if state.structure == "bullish" else -1.0 if state.structure == "bearish" else 0.0
        persistence[index] = float(state.persistence)
        strength[index] = float(state.strength)
        bos[index] = 1.0 if state.bos == "up" else -1.0 if state.bos == "down" else 0.0
        choch[index] = 1.0 if state.choch == "up" else -1.0 if state.choch == "down" else 0.0
        if state.retracement is not None and np.isfinite(state.retracement):
            retracement[index] = float(state.retracement)
        width = atr[index]
        if np.isfinite(width) and width > 0 and state.support is not None:
            support_dist[index] = (float(close[index]) - float(state.support)) / width
        if np.isfinite(width) and width > 0 and state.resistance is not None:
            resistance_dist[index] = (float(state.resistance) - float(close[index])) / width
    relation = clock.last_relation
    columns = {
        "structure_side": side,
        "structure_persistence": persistence,
        "structure_strength": strength,
        "structure_bos": bos,
        "structure_choch": choch,
        "structure_retracement": retracement,
        "has_swing": clock.has_swing,
        "last_direction": clock.last_direction,
        "bars_since_swing": clock.bars_since,
        "leg_atr": clock.leg_atr,
        "support_dist": support_dist,
        "resistance_dist": resistance_dist,
    }
    for name in ("HH", "HL", "LH", "LL", "EH", "EL"):
        columns[f"last_{name.lower()}"] = (relation == name).astype(np.float64)
    return columns


def _ordered_candles(candles: pd.DataFrame) -> pd.DataFrame:
    required = ("open_time_ms", "available_at_ms", "open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in candles.columns]
    if missing:
        raise SwingError(f"candles are missing {', '.join(missing)}")
    frame = candles.loc[:, list(required)].copy()
    return frame.sort_values(["open_time_ms", "available_at_ms"], kind="mergesort").reset_index(drop=True)


def _atr(candles: pd.DataFrame) -> np.ndarray:
    return wilder_atr(
        candles["high"].to_numpy(dtype=np.float64),
        candles["low"].to_numpy(dtype=np.float64),
        candles["close"].to_numpy(dtype=np.float64),
        ATR_LENGTH,
    )


def _matrix(frame: pd.DataFrame, feature_names: tuple[str, ...]) -> np.ndarray:
    values = frame.loc[:, list(feature_names)].to_numpy(dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise SwingError("a model row is missing a feature")
    return values


def _encode(labels: pd.Series) -> np.ndarray:
    names = labels.to_numpy(dtype=object)
    index = np.full(names.shape[0], -1, dtype=np.int64)
    for name, slot in CLASS_INDEX.items():
        index[names == name] = slot
    if index.size == 0 or np.any(index < 0):
        raise SwingError("a label is outside the swing classes")
    return index


def _require_block(frame: pd.DataFrame, mask: np.ndarray, name: str, feature_names: tuple[str, ...]) -> None:
    block = frame.loc[mask]
    if block.empty:
        raise SwingError(f"the {name} block has no labeled rows")
    present = set(block["label"].astype(str))
    if len(present) < 2 and name.endswith("fit"):
        raise SwingError(f"the {name} block has fewer than two classes")
    _matrix(block, feature_names)


def _block(frame: pd.DataFrame) -> dict:
    labels = frame["label"].to_numpy(dtype=object)
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    return {
        "rows": int(len(frame)),
        "first_bar": int(frame["bar_index"].iloc[0]),
        "last_bar": int(frame["bar_index"].iloc[-1]),
        "max_label_end": int(frame["label_end"].max()),
        "first_open_time_utc": format_utc(int(opens[0])),
        "last_open_time_utc": format_utc(int(opens[-1])),
        "class_share": {name: float(np.mean(labels == name)) for name in CLASSES},
    }


def _fit_booster(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    params: SwingParams,
    weights: np.ndarray,
    *,
    scale_name: str = "micro",
    feature_names: tuple[str, ...] | None = None,
) -> lgb.Booster:
    names = list(feature_names or DEFAULT_FEATURE_COLUMNS)
    tuned = params.boost_settings(scale_name)
    train = lgb.Dataset(x_train, label=y_train, weight=weights, feature_name=names, free_raw_data=False)
    valid = lgb.Dataset(x_valid, label=y_valid, reference=train, feature_name=names, free_raw_data=False)
    return lgb.train(
        {
            "objective": "multiclass",
            "num_class": len(CLASSES),
            "metric": "multi_logloss",
            "learning_rate": tuned["learning_rate"],
            "num_leaves": int(tuned["num_leaves"]),
            "min_child_samples": int(tuned["min_child_samples"]),
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "seed": params.seed,
            "bagging_seed": params.seed,
            "feature_fraction_seed": params.seed,
            "verbosity": -1,
            "force_col_wise": True,
            "num_threads": 0,
        },
        train,
        num_boost_round=params.n_estimators,
        valid_sets=[valid],
        valid_names=["validation"],
        callbacks=[
            lgb.early_stopping(params.early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )


def _fit_binary_booster(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    params: SwingParams,
    weights: np.ndarray,
    *,
    scale_name: str,
    feature_names: tuple[str, ...] | None = None,
) -> lgb.Booster:
    tuned = params.boost_settings(scale_name)
    settings = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": tuned["learning_rate"],
        "num_leaves": max(15, int(tuned["num_leaves"]) // 2),
        "min_child_samples": int(tuned["min_child_samples"]),
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": params.seed,
        "bagging_seed": params.seed,
        "feature_fraction_seed": params.seed,
        "verbosity": -1,
        "force_col_wise": True,
        "num_threads": 0,
    }
    return _fit_binary_booster_settings(
        x_train,
        y_train,
        x_valid,
        y_valid,
        params,
        weights,
        feature_names=feature_names,
        settings=settings,
        n_estimators=max(80, params.n_estimators // 3),
    )


def _fit_binary_booster_settings(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    params: SwingParams,
    weights: np.ndarray | None,
    *,
    feature_names: tuple[str, ...] | None,
    settings: dict,
    n_estimators: int,
) -> lgb.Booster:
    names = list(feature_names or DEFAULT_FEATURE_COLUMNS)
    train = lgb.Dataset(
        x_train,
        label=y_train,
        weight=weights,
        feature_name=names,
        free_raw_data=False,
    )
    valid = lgb.Dataset(x_valid, label=y_valid, reference=train, feature_name=names, free_raw_data=False)
    return lgb.train(
        settings,
        train,
        num_boost_round=int(n_estimators),
        valid_sets=[valid],
        valid_names=["validation"],
        callbacks=[
            lgb.early_stopping(params.early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )


def _best_iteration(booster: lgb.Booster, fallback: int) -> int:
    iteration = int(booster.best_iteration or 0)
    if iteration < 1:
        return int(fallback)
    return iteration


def _importance(booster: lgb.Booster, iteration: int, feature_names: tuple[str, ...]) -> list[dict]:
    gain = booster.feature_importance(importance_type="gain", iteration=iteration).astype(np.float64)
    total = float(gain.sum()) or 1.0
    order = np.argsort(-gain)
    return [
        {"feature": feature_names[int(index)], "gain_share": float(gain[int(index)] / total)}
        for index in order
        if gain[int(index)] > 0
    ]


if __name__ == "__main__":
    main()
