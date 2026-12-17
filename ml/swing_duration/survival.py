
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
import json

from ml.swing_duration.features import FEATURE_COLUMNS
from ml.swing_duration.quantile import make_feature_matrix
from inspect import signature
from pathlib import Path
from ml.swing_duration.quantile import QUANTILES


MODEL_VERSION = "1.0.0"

TIME_FEATURE_COLUMNS = (
    "future_step",
    "future_step_ratio",
    "future_step_log",
)

SURVIVAL_FEATURE_COLUMNS = (
    *FEATURE_COLUMNS,
    *TIME_FEATURE_COLUMNS,
)

DEFAULT_MAX_EXPANDED_ROWS = 2_000_000


# =====================================================
# HORIZON VALIDATION
# =====================================================

def validate_horizon(horizon):

    if (
        isinstance(horizon, (bool, np.bool_))
        or not isinstance(horizon, (int, np.integer))
        or horizon < 1
    ):
        raise ValueError("Invalid horizon")

    return int(horizon)


# =====================================================
# OBSERVATION VALIDATION
# =====================================================

def validate_observations(
    durations,
    events,
    horizon,
):

    horizon = validate_horizon(horizon)

    durations = np.asarray(
        durations,
        dtype=float,
    )

    events = np.asarray(
        events,
        dtype=float,
    )

    if durations.ndim != 1 or events.ndim != 1:
        raise ValueError(
            "Durations and events must be one-dimensional"
        )

    if len(durations) != len(events):
        raise ValueError(
            "Observation length mismatch"
        )

    if len(durations) == 0:
        raise ValueError("Empty observations")

    if (
        not np.isfinite(durations).all()
        or (durations < 1).any()
        or (durations > horizon).any()
        or (durations != np.floor(durations)).any()
    ):
        raise ValueError(
            "Invalid observation durations"
        )

    if not np.isin(events, [0, 1]).all():
        raise ValueError(
            "Events must be binary"
        )

    return (
        durations.astype(np.int64),
        events.astype(np.int8),
    )


# =====================================================
# FUTURE TIME FEATURES
# =====================================================

def make_time_features(
    steps,
    horizon,
):

    horizon = validate_horizon(horizon)

    steps = np.asarray(
        steps,
        dtype=float,
    )

    if (
        steps.ndim != 1
        or not np.isfinite(steps).all()
        or (steps < 1).any()
        or (steps > horizon).any()
        or (steps != np.floor(steps)).any()
    ):
        raise ValueError(
            "Invalid future steps"
        )

    return pd.DataFrame({
        "future_step": steps,
        "future_step_ratio": (
            steps / float(horizon)
        ),
        "future_step_log": np.log1p(steps),
    })


# =====================================================
# PERSON-PERIOD DATASET
# =====================================================

def build_person_period_dataset(
    frame,
    durations,
    events,
    horizon,
    observation_weights=None,
    max_expanded_rows=DEFAULT_MAX_EXPANDED_ROWS,
):
    """
    Expand each observation into discrete future
    time steps.

    Event observation:
        duration=3, event=1 -> [0, 0, 1]

    Censored observation:
        duration=3, event=0 -> [0, 0, 0]

    Market features remain frozen at the original
    prediction time.
    """

    horizon = validate_horizon(horizon)

    durations, events = validate_observations(
        durations,
        events,
        horizon,
    )

    if len(frame) != len(durations):
        raise ValueError(
            "Frame and observation length mismatch"
        )

    expanded_rows = int(
        durations.sum()
    )

    if expanded_rows > max_expanded_rows:
        raise MemoryError(
            f"Expansion requires {expanded_rows:,} rows; "
            f"limit is {max_expanded_rows:,}"
        )

    X = make_feature_matrix(frame)

    if observation_weights is None:

        observation_weights = np.ones(
            len(frame),
            dtype=float,
        )

    else:

        observation_weights = np.asarray(
            observation_weights,
            dtype=float,
        )

        if (
            observation_weights.ndim != 1
            or len(observation_weights) != len(frame)
            or not np.isfinite(
                observation_weights
            ).all()
            or (observation_weights <= 0).any()
        ):
            raise ValueError(
                "Invalid observation weights"
            )

    # Map each expanded row to its original
    # observation.

    observation_ids = np.repeat(
        np.arange(len(frame)),
        durations,
    )

    # Starting offset of each observation.

    offsets = (
        np.cumsum(durations) - durations
    )

    # Generate future steps:
    # [1, 2, 3, 1, 2, 3, 4, ...]

    steps = (
        np.arange(expanded_rows)
        - np.repeat(offsets, durations)
        + 1
    )

    # Repeat only point-in-time market features.

    expanded = X.iloc[
        observation_ids
    ].reset_index(drop=True)

    time_features = make_time_features(
        steps,
        horizon,
    )

    expanded = pd.concat(
        [expanded, time_features],
        axis=1,
    )

    # Positive label only at the observed event.

    expanded["hazard_target"] = (
        (steps == durations[observation_ids])
        & (events[observation_ids] == 1)
    ).astype(np.int8)

    # Preserve the original observation weight
    # at every observed time step.
    #
    # This corresponds to a weighted
    # discrete-time likelihood.

    expanded["sample_weight"] = (
        observation_weights[observation_ids]
    )

    # Metadata only. Never model features.

    expanded["observation_id"] = observation_ids

    return expanded


# =====================================================
# SURVIVAL FEATURE MATRIX
# =====================================================

def make_survival_feature_matrix(frame):

    missing = [
        name
        for name in SURVIVAL_FEATURE_COLUMNS
        if name not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Missing survival features: {missing}"
        )

    matrix = frame.loc[
        :, list(SURVIVAL_FEATURE_COLUMNS)
    ].astype(float)

    if not np.isfinite(
        matrix.to_numpy()
    ).all():
        raise ValueError(
            "Non-finite survival features"
        )

    return matrix


# =====================================================
# PREDICTION DATASET
# =====================================================

def build_prediction_dataset(
    frame,
    horizon,
    max_expanded_rows=DEFAULT_MAX_EXPANDED_ROWS,
):
    """
    Expand live observations across the entire
    prediction horizon.

    No target columns or future labels required.
    """

    horizon = validate_horizon(horizon)

    expanded_rows = len(frame) * horizon

    if expanded_rows > max_expanded_rows:
        raise MemoryError(
            "Prediction expansion exceeds row limit"
        )

    X = make_feature_matrix(frame)

    observation_ids = np.repeat(
        np.arange(len(frame)),
        horizon,
    )

    steps = np.tile(
        np.arange(1, horizon + 1),
        len(frame),
    )

    expanded = X.iloc[
        observation_ids
    ].reset_index(drop=True)

    time_features = make_time_features(
        steps,
        horizon,
    )

    return pd.concat(
        [expanded, time_features],
        axis=1,
    )


# =====================================================
# HAZARD VALIDATION
# =====================================================

def validate_hazards(hazards):

    hazards = np.asarray(
        hazards,
        dtype=float,
    )

    if hazards.ndim not in (1, 2):
        raise ValueError(
            "Invalid hazard shape"
        )

    if hazards.shape[-1] == 0:
        raise ValueError(
            "Empty hazard horizon"
        )

    if (
        not np.isfinite(hazards).all()
        or (hazards < 0).any()
        or (hazards > 1).any()
    ):
        raise ValueError(
            "Hazards must be between zero and one"
        )

    return hazards


# =====================================================
# HAZARD -> SURVIVAL
# =====================================================

def hazards_to_survival(hazards):
    """
    S(k) = product(1 - h(j))
    """

    hazards = validate_hazards(hazards)

    return np.cumprod(
        1.0 - hazards,
        axis=-1,
    )


# =====================================================
# HAZARD -> CUMULATIVE EVENT PROBABILITY
# =====================================================

def hazards_to_event_probability(hazards):
    """
    F(k) = 1 - S(k)
    """

    survival = hazards_to_survival(
        hazards
    )

    return 1.0 - survival


# =====================================================
# HAZARD -> EXACT EVENT PROBABILITY
# =====================================================

def hazards_to_event_pmf(hazards):
    """
    P(T=k) = S(k-1) * h(k)
    """

    hazards = validate_hazards(hazards)

    survival = hazards_to_survival(
        hazards
    )

    initial = np.ones(
        (*hazards.shape[:-1], 1),
        dtype=float,
    )

    previous_survival = np.concatenate(
        [
            initial,
            survival[..., :-1],
        ],
        axis=-1,
    )

    return previous_survival * hazards


# =====================================================
# UNCONDITIONAL DURATION QUANTILES
# =====================================================

def survival_quantile(
    hazards,
    quantile=0.50,
):
    """
    Return the earliest future step at which
    cumulative event probability reaches quantile.

    Return NaN if the probability is not reached
    within the available horizon.
    """

    if not 0 < quantile < 1:
        raise ValueError(
            "Invalid quantile"
        )

    probabilities = (
        hazards_to_event_probability(hazards)
    )

    reached = probabilities >= quantile

    if probabilities.ndim == 1:

        if not reached.any():
            return float("nan")

        return float(
            np.argmax(reached) + 1
        )

    first_step = (
        np.argmax(reached, axis=1) + 1
    ).astype(float)

    first_step[
        ~reached.any(axis=1)
    ] = np.nan

    return first_step


# =====================================================
# CONDITIONAL DURATION QUANTILES
# =====================================================

def conditional_duration_quantile(
    hazards,
    quantile=0.50,
):
    """
    Quantile conditional on an event occurring
    within the prediction horizon.
    """

    if not 0 < quantile < 1:
        raise ValueError(
            "Invalid quantile"
        )

    probabilities = (
        hazards_to_event_probability(hazards)
    )

    total_probability = (
        probabilities[..., -1:]
    )

    conditional_cdf = np.divide(
        probabilities,
        total_probability,
        out=np.zeros_like(probabilities),
        where=total_probability > 0,
    )

    reached = conditional_cdf >= quantile

    if probabilities.ndim == 1:

        if not reached.any():
            return float("nan")

        return float(
            np.argmax(reached) + 1
        )

    first_step = (
        np.argmax(reached, axis=1) + 1
    ).astype(float)

    first_step[
        ~reached.any(axis=1)
    ] = np.nan

    return first_step


# =====================================================
# RESTRICTED EXPECTED DURATION
# =====================================================

def restricted_mean_duration(hazards):
    """
    Expected min(T, horizon).

    This is not the unrestricted expected
    event duration.
    """

    survival = hazards_to_survival(
        hazards
    )

    return 1.0 + survival[
        ..., :-1
    ].sum(axis=-1)


# =====================================================
# LIGHTGBM HAZARD CLASSIFIER CONFIGURATION
# =====================================================

DEFAULT_SURVIVAL_PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "max_depth": 5,
    "min_child_samples": 100,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "colsample_bytree": 0.85,
    "subsample": 0.85,
    "subsample_freq": 1,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}


# =====================================================
# TEMPORAL SPLIT VALIDATION
# =====================================================

def validate_survival_split(
    train_frame,
    validation_frame,
    train_durations,
    validation_durations,
):
    """
    Ensure that training follow-up periods do not
    overlap the validation prediction period.

    bar_index must represent the original candle
    position, not a reset DataFrame index.
    """

    for name, frame, durations in (
        ("training", train_frame, train_durations),
        ("validation", validation_frame, validation_durations),
    ):

        if frame.empty:
            raise ValueError(f"Empty {name} dataset")

        if "bar_index" not in frame.columns:
            raise ValueError(
                f"Missing {name} bar_index"
            )

        indices = frame["bar_index"].to_numpy(
            dtype=float
        )

        if (
            not np.isfinite(indices).all()
            or (indices < 0).any()
            or (indices != np.floor(indices)).any()
        ):
            raise ValueError(
                f"Invalid {name} bar indices"
            )

        if len(indices) != len(durations):
            raise ValueError(
                f"{name} duration length mismatch"
            )

    train_indices = train_frame[
        "bar_index"
    ].to_numpy(dtype=np.int64)

    validation_indices = validation_frame[
        "bar_index"
    ].to_numpy(dtype=np.int64)

    train_end = (
        train_indices
        + np.asarray(train_durations, dtype=np.int64)
    )

    # Use the actual label information boundary
    # when available.

    if "label_end" in train_frame.columns:

        label_end = train_frame[
            "label_end"
        ].to_numpy(dtype=float)

        if (
            not np.isfinite(label_end).all()
            or (label_end < train_indices).any()
        ):
            raise ValueError(
                "Invalid training label boundaries"
            )

        train_end = np.maximum(
            train_end,
            label_end,
        )

    if train_end.max() >= validation_indices.min():

        raise ValueError(
            "Training follow-up overlaps "
            "validation period"
        )

    # Reject shared completed structural events.
    # Negative event IDs represent no-event rows.

    if (
        "event_id" in train_frame.columns
        and "event_id" in validation_frame.columns
    ):

        train_ids = set(
            train_frame.loc[
                train_frame["event_id"].ge(0),
                "event_id",
            ]
        )

        validation_ids = set(
            validation_frame.loc[
                validation_frame["event_id"].ge(0),
                "event_id",
            ]
        )

        if train_ids.intersection(validation_ids):

            raise ValueError(
                "Training and validation event overlap"
            )


# =====================================================
# LIGHTGBM BINARY API COMPATIBILITY
# =====================================================

def fit_hazard_classifier(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    train_weights,
    val_weights,
    callbacks=None,
):
    """
    Support both the newer eval_X/eval_y API
    and the legacy eval_set API.
    """

    fit_parameters = signature(
        model.fit
    ).parameters

    y_train = np.asarray(
        y_train,
        dtype=np.int8,
    ).reshape(-1)

    y_val = np.asarray(
        y_val,
        dtype=np.int8,
    ).reshape(-1)

    train_weights = np.asarray(
        train_weights,
        dtype=float,
    ).reshape(-1)

    val_weights = np.asarray(
        val_weights,
        dtype=float,
    ).reshape(-1)

    fit_kwargs = {
        "sample_weight": train_weights,
        "eval_sample_weight": [val_weights],
        "eval_metric": "binary_logloss",
        "callbacks": (
            callbacks
            if callbacks is not None
            else []
        ),
    }

    # New LightGBM API

    if (
        "eval_X" in fit_parameters
        and "eval_y" in fit_parameters
    ):

        fit_kwargs["eval_X"] = X_val
        fit_kwargs["eval_y"] = y_val

    # Legacy LightGBM API

    elif "eval_set" in fit_parameters:

        fit_kwargs["eval_set"] = [
            (X_val, y_val)
        ]

    else:

        raise RuntimeError(
            "Unsupported LightGBM validation API. "
            f"Installed version: {lgb.__version__}"
        )

    model.fit(
        X_train,
        y_train,
        **fit_kwargs,
    )

    return model


# =====================================================
# DURATION SURVIVAL MODEL
# =====================================================

class DurationSurvivalModel:

    def __init__(
        self,
        horizon,
        params=None,
        min_train_events=100,
        min_validation_events=30,
        early_stopping_rounds=50,
        max_expanded_rows=DEFAULT_MAX_EXPANDED_ROWS,
    ):

        self.horizon = validate_horizon(horizon)

        if (
            min_train_events < 1
            or min_validation_events < 1
            or early_stopping_rounds < 1
            or max_expanded_rows < 1
        ):
            raise ValueError(
                "Invalid training requirements"
            )

        self.params = DEFAULT_SURVIVAL_PARAMS.copy()

        if params:
            self.params.update(params)

        # Protect the probability-learning objective.

        for name in (
            "objective",
            "metric",
            "class_weight",
            "is_unbalance",
            "unbalance",
            "unbalanced_sets",
            "scale_pos_weight",
        ):
            self.params.pop(name, None)

        self.min_train_events = int(
            min_train_events
        )

        self.min_validation_events = int(
            min_validation_events
        )

        self.early_stopping_rounds = int(
            early_stopping_rounds
        )

        self.max_expanded_rows = int(
            max_expanded_rows
        )

        self.model = None

        self.training_info = {}


    # =================================================
    # VALIDATE EVENT COUNTS
    # =================================================

    def _validate_event_count(
        self,
        frame,
        events,
        minimum,
        name,
    ):

        observed = int(events.sum())

        if "event_id" in frame.columns:

            event_ids = frame.loc[
                events == 1,
                "event_id",
            ]

            if (
                event_ids.isna().any()
                or event_ids.lt(0).any()
            ):
                raise ValueError(
                    f"Invalid {name} event IDs"
                )

            unique_events = int(
                event_ids.nunique()
            )

        else:

            # Without structural event IDs,
            # count observed event rows.

            unique_events = None

        effective_count = (
            unique_events
            if unique_events is not None
            else observed
        )

        if effective_count < minimum:

            raise ValueError(
                f"Insufficient {name} events: "
                f"{effective_count} < {minimum}"
            )

        return observed, unique_events


    # =================================================
    # MODEL TRAINING
    # =================================================

    def fit(
        self,
        train_frame,
        validation_frame,
        train_durations,
        train_events,
        validation_durations,
        validation_events,
        train_weights=None,
        validation_weights=None,
        verbose=True,
    ):

        # ---------------------------------------------
        # Validate observations
        # ---------------------------------------------

        train_durations, train_events = (
            validate_observations(
                train_durations,
                train_events,
                self.horizon,
            )
        )

        validation_durations, validation_events = (
            validate_observations(
                validation_durations,
                validation_events,
                self.horizon,
            )
        )

        if len(train_frame) != len(train_events):
            raise ValueError(
                "Training observation length mismatch"
            )

        if len(validation_frame) != len(validation_events):
            raise ValueError(
                "Validation observation length mismatch"
            )

        # ---------------------------------------------
        # Leakage protection
        # ---------------------------------------------

        validate_survival_split(
            train_frame,
            validation_frame,
            train_durations,
            validation_durations,
        )

        # ---------------------------------------------
        # Validate event counts
        # ---------------------------------------------

        train_event_count, train_unique_events = (
            self._validate_event_count(
                train_frame,
                train_events,
                self.min_train_events,
                "training",
            )
        )

        val_event_count, val_unique_events = (
            self._validate_event_count(
                validation_frame,
                validation_events,
                self.min_validation_events,
                "validation",
            )
        )

        # ---------------------------------------------
        # Training summary
        # ---------------------------------------------

        if verbose:

            print("\n" + "=" * 70, flush=True)

            print(
                "TRAINING SWING CONFIRMATION "
                "SURVIVAL MODEL",
                flush=True,
            )

            print("=" * 70, flush=True)

            print(
                f"LightGBM: {lgb.__version__}",
                flush=True,
            )

            print(
                f"Horizon: {self.horizon}",
                flush=True,
            )

            print(
                f"Training observations: "
                f"{len(train_frame):,}",
                flush=True,
            )

            print(
                f"Training observed events: "
                f"{train_event_count:,}",
                flush=True,
            )

            print(
                f"Training censored observations: "
                f"{len(train_frame) - train_event_count:,}",
                flush=True,
            )

            print(
                f"Validation observations: "
                f"{len(validation_frame):,}",
                flush=True,
            )

        # ---------------------------------------------
        # Expand training observations
        # ---------------------------------------------

        if verbose:

            print(
                "\n[1/4] Expanding training observations...",
                flush=True,
            )

        train_expanded = build_person_period_dataset(
            frame=train_frame,
            durations=train_durations,
            events=train_events,
            horizon=self.horizon,
            observation_weights=train_weights,
            max_expanded_rows=self.max_expanded_rows,
        )

        if verbose:

            print(
                f"Training expanded rows: "
                f"{len(train_expanded):,}",
                flush=True,
            )

        # ---------------------------------------------
        # Expand validation observations
        # ---------------------------------------------

        if verbose:

            print(
                "\n[2/4] Expanding validation observations...",
                flush=True,
            )

        val_expanded = build_person_period_dataset(
            frame=validation_frame,
            durations=validation_durations,
            events=validation_events,
            horizon=self.horizon,
            observation_weights=validation_weights,
            max_expanded_rows=self.max_expanded_rows,
        )

        if verbose:

            print(
                f"Validation expanded rows: "
                f"{len(val_expanded):,}",
                flush=True,
            )

        # ---------------------------------------------
        # Build model matrices
        # ---------------------------------------------

        X_train = make_survival_feature_matrix(
            train_expanded
        )

        X_val = make_survival_feature_matrix(
            val_expanded
        )

        y_train = train_expanded[
            "hazard_target"
        ].to_numpy(dtype=np.int8)

        y_val = val_expanded[
            "hazard_target"
        ].to_numpy(dtype=np.int8)

        w_train = train_expanded[
            "sample_weight"
        ].to_numpy(dtype=float)

        w_val = val_expanded[
            "sample_weight"
        ].to_numpy(dtype=float)

        if len(np.unique(y_train)) != 2:

            raise ValueError(
                "Training hazard targets must "
                "contain both classes"
            )

        if len(np.unique(y_val)) != 2:

            raise ValueError(
                "Validation hazard targets must "
                "contain both classes"
            )

        train_expanded_rows = len(train_expanded)

        val_expanded_rows = len(val_expanded)

        train_positive_rate = float(
            y_train.mean()
        )

        val_positive_rate = float(
            y_val.mean()
        )

        # Release expanded DataFrames before training.

        del train_expanded
        del val_expanded

        # ---------------------------------------------
        # Train binary hazard classifier
        # ---------------------------------------------

        if verbose:

            print(
                "\n[3/4] Training LightGBM hazard classifier...",
                flush=True,
            )

            print(
                f"Features: {X_train.shape[1]}",
                flush=True,
            )

            print(
                f"Training positive rate: "
                f"{train_positive_rate:.4%}",
                flush=True,
            )

            print(
                f"Validation positive rate: "
                f"{val_positive_rate:.4%}",
                flush=True,
            )

        model = lgb.LGBMClassifier(
            objective="binary",
            metric="binary_logloss",
            **self.params,
        )

        callbacks = [

            lgb.early_stopping(
                stopping_rounds=(
                    self.early_stopping_rounds
                ),
                verbose=verbose,
            ),

            lgb.log_evaluation(
                period=50 if verbose else 0,
            ),
        ]

        fit_hazard_classifier(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            train_weights=w_train,
            val_weights=w_val,
            callbacks=callbacks,
        )

        # ---------------------------------------------
        # Collect training metadata
        # ---------------------------------------------

        if verbose:

            print(
                "\n[4/4] Collecting training metadata...",
                flush=True,
            )

        best_iteration = int(
            model.best_iteration_
            or model.booster_.current_iteration()
        )

        validation_hazards = model.predict_proba(
            X_val,
            num_iteration=best_iteration,
        )[:, 1]

        epsilon = 1e-12

        probabilities = np.clip(
            validation_hazards,
            epsilon,
            1.0 - epsilon,
        )

        losses = -(
            y_val * np.log(probabilities)
            + (1 - y_val)
            * np.log1p(-probabilities)
        )

        validation_logloss = float(
            np.average(
                losses,
                weights=w_val,
            )
        )

        validation_brier = float(
            np.average(
                (validation_hazards - y_val) ** 2,
                weights=w_val,
            )
        )

        self.training_info = {

            "target": "confirmation",

            "horizon": self.horizon,

            "train_observations": len(train_frame),

            "validation_observations": len(
                validation_frame
            ),

            "train_events": train_event_count,

            "validation_events": val_event_count,

            "train_unique_events": train_unique_events,

            "validation_unique_events": val_unique_events,

            "train_censored": (
                len(train_frame) - train_event_count
            ),

            "validation_censored": (
                len(validation_frame) - val_event_count
            ),

            "train_expanded_rows": train_expanded_rows,

            "validation_expanded_rows": val_expanded_rows,

            "train_positive_rate": train_positive_rate,

            "validation_positive_rate": val_positive_rate,

            "best_iteration": best_iteration,

            "validation_hazard_logloss": (
                validation_logloss
            ),

            "validation_hazard_brier": (
                validation_brier
            ),

            "feature_columns": list(
                SURVIVAL_FEATURE_COLUMNS
            ),

            "lightgbm_version": lgb.__version__,
        }

        self.model = model.booster_

        if verbose:

            print("\n" + "=" * 70, flush=True)

            print(
                "SURVIVAL TRAINING COMPLETED",
                flush=True,
            )

            print(
                f"Best iteration: {best_iteration}",
                flush=True,
            )

            print(
                f"Validation hazard log loss: "
                f"{validation_logloss:.6f}",
                flush=True,
            )

            print(
                f"Validation hazard Brier score: "
                f"{validation_brier:.6f}",
                flush=True,
            )

            print("=" * 70, flush=True)

        return self


    # =================================================
    # FITTED MODEL VALIDATION
    # =================================================

    def _require_fitted(self):

        if self.model is None:

            raise RuntimeError(
                "Survival model is not fitted"
            )


    # =================================================
    # HAZARD PREDICTION
    # =================================================

    def predict_hazards(
        self,
        frame,
        batch_size=2048,
    ) -> np.ndarray:
        """
        Predict hazard probabilities.

        Output shape:
            (number_of_observations, horizon)

        Column zero represents future step one.
        """

        self._require_fitted()

        if (
            not isinstance(
                batch_size,
                (int, np.integer),
            )
            or isinstance(
                batch_size,
                (bool, np.bool_),
            )
            or batch_size < 1
        ):
            raise ValueError(
                "Invalid prediction batch size"
            )

        # Validate the feature contract even
        # when the input is empty.

        make_feature_matrix(frame)

        n = len(frame)

        if n == 0:

            return np.empty(
                (0, self.horizon),
                dtype=float,
            )

        # Automatically reduce the batch size
        # to respect the expansion limit.

        max_batch_size = (
            self.max_expanded_rows
            // self.horizon
        )

        if max_batch_size < 1:

            raise MemoryError(
                "Prediction horizon exceeds "
                "the expansion row limit"
            )

        batch_size = min(
            int(batch_size),
            max_batch_size,
        )

        predictions = np.empty(
            (n, self.horizon),
            dtype=float,
        )

        best_iteration = (
            self.training_info.get(
                "best_iteration"
            )
        )

        for start in range(
            0,
            n,
            batch_size,
        ):

            end = min(
                start + batch_size,
                n,
            )

            batch = frame.iloc[
                start:end
            ]

            expanded = (
                build_prediction_dataset(
                    frame=batch,
                    horizon=self.horizon,
                    max_expanded_rows=(
                        self.max_expanded_rows
                    ),
                )
            )

            X = make_survival_feature_matrix(
                expanded
            )

            raw = self.model.predict(
                X,
                num_iteration=best_iteration,
                validate_features=True,
            )

            raw = np.asarray(
                raw,
                dtype=float,
            )

            expected_shape = (
                len(batch) * self.horizon,
            )

            if raw.shape != expected_shape:

                raise ValueError(
                    "Unexpected hazard prediction shape"
                )

            hazards = raw.reshape(
                len(batch),
                self.horizon,
            )

            validate_hazards(hazards)

            predictions[start:end] = hazards

        return predictions


    # =================================================
    # SURVIVAL CURVE
    # =================================================

    def predict_survival(
        self,
        frame,
        batch_size=2048,
    ) -> np.ndarray:
        """
        Probability of remaining unconfirmed
        after each future candle.
        """

        hazards = self.predict_hazards(
            frame,
            batch_size=batch_size,
        )

        return hazards_to_survival(
            hazards
        )


    # =================================================
    # CUMULATIVE EVENT PROBABILITY
    # =================================================

    def predict_event_probability(
        self,
        frame,
        batch_size=2048,
    ) -> np.ndarray:
        """
        Probability of confirmation on or
        before each future candle.
        """

        hazards = self.predict_hazards(
            frame,
            batch_size=batch_size,
        )

        return hazards_to_event_probability(
            hazards
        )


    # =================================================
    # EXACT EVENT PROBABILITY
    # =================================================

    def predict_event_pmf(
        self,
        frame,
        batch_size=2048,
    ) -> np.ndarray:
        """
        Probability of confirmation at each
        exact future candle.
        """

        hazards = self.predict_hazards(
            frame,
            batch_size=batch_size,
        )

        return hazards_to_event_pmf(
            hazards
        )


    # =================================================
    # DURATION QUANTILES
    # =================================================

    def predict_duration_quantiles(
        self,
        frame,
        conditional=True,
        batch_size=2048,
    ) -> np.ndarray:
        """
        Return Q10, Q25, Q50, Q75 and Q90.

        conditional=True:
            Condition on confirmation occurring
            within the forecast horizon.

        conditional=False:
            Return unconditional event-time
            quantiles. Unreachable quantiles
            remain NaN.
        """

        hazards = self.predict_hazards(
            frame,
            batch_size=batch_size,
        )

        quantile_function = (
            conditional_duration_quantile
            if conditional
            else survival_quantile
        )

        predictions = [

            quantile_function(
                hazards,
                quantile=q,
            )

            for q in QUANTILES
        ]

        return np.column_stack(
            predictions
        )


    # =================================================
    # CONSOLIDATED PREDICTION FRAME
    # =================================================

    def predict_frame(
        self,
        frame,
        probability_steps=None,
        batch_size=2048,
    ) -> pd.DataFrame:
        """
        Return a consolidated confirmation
        duration forecast.

        Compute hazards once and reuse them
        for all derived statistics.
        """

        self._require_fitted()

        if probability_steps is None:

            probability_steps = (
                1,
                5,
                10,
                20,
                30,
                45,
                60,
                90,
                120,
                180,
                self.horizon,
            )

            probability_steps = [
                k
                for k in probability_steps
                if k <= self.horizon
            ]

        else:

            probability_steps = list(
                probability_steps
            )

            for k in probability_steps:

                if (
                    isinstance(
                        k,
                        (bool, np.bool_),
                    )
                    or not isinstance(
                        k,
                        (int, np.integer),
                    )
                    or k < 1
                    or k > self.horizon
                ):
                    raise ValueError(
                        f"Invalid probability step: {k}"
                    )

        probability_steps = sorted(
            set(probability_steps)
        )

        hazards = self.predict_hazards(
            frame,
            batch_size=batch_size,
        )

        survival = hazards_to_survival(
            hazards
        )

        probabilities = (
            hazards_to_event_probability(
                hazards
            )
        )

        pmf = hazards_to_event_pmf(
            hazards
        )

        result = {

            "horizon": np.full(
                len(frame),
                self.horizon,
                dtype=np.int64,
            ),

            "event_probability": (
                probabilities[:, -1]
            ),

            "no_event_probability": (
                survival[:, -1]
            ),

            "restricted_mean_duration": (
                restricted_mean_duration(
                    hazards
                )
            ),
        }

        # ---------------------------------------------
        # Conditional and unconditional quantiles
        # ---------------------------------------------

        for q in QUANTILES:

            name = f"q{round(q * 100):02d}"

            result[
                f"conditional_{name}"
            ] = conditional_duration_quantile(
                hazards,
                quantile=q,
            )

            result[
                f"unconditional_{name}"
            ] = survival_quantile(
                hazards,
                quantile=q,
            )

        # ---------------------------------------------
        # Cumulative event probability checkpoints
        # ---------------------------------------------

        for k in probability_steps:

            result[
                f"event_probability_{k}"
            ] = probabilities[:, k - 1]

        # ---------------------------------------------
        # Most probable exact confirmation step
        # ---------------------------------------------

        if len(frame) > 0:

            mode = (
                np.argmax(
                    pmf,
                    axis=1,
                ) + 1
            ).astype(float)

            mode_probability = np.max(
                pmf,
                axis=1,
            )

            mode[
                probabilities[:, -1] <= 0
            ] = np.nan

        else:

            mode = np.empty(
                0,
                dtype=float,
            )

            mode_probability = np.empty(
                0,
                dtype=float,
            )

        result["event_mode_step"] = mode

        result[
            "event_mode_probability"
        ] = mode_probability

        return pd.DataFrame(
            result,
            index=frame.index,
        )


    # =================================================
    # SAVE MODEL
    # =================================================

    def save(
        self,
        directory,
    ):

        self._require_fitted()

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        model_filename = "hazard_model.txt"

        model_path = (
            directory / model_filename
        )

        best_iteration = (
            self.training_info.get(
                "best_iteration"
            )
        )

        self.model.save_model(
            str(model_path),
            num_iteration=best_iteration,
        )

        metadata = {

            "version": MODEL_VERSION,

            "model_type": (
                "discrete_time_survival"
            ),

            "target": "confirmation",

            "horizon": self.horizon,

            "quantiles": list(
                QUANTILES
            ),

            "feature_columns": list(
                SURVIVAL_FEATURE_COLUMNS
            ),

            "params": self.params,

            "min_train_events": (
                self.min_train_events
            ),

            "min_validation_events": (
                self.min_validation_events
            ),

            "early_stopping_rounds": (
                self.early_stopping_rounds
            ),

            "max_expanded_rows": (
                self.max_expanded_rows
            ),

            "training_info": (
                self.training_info
            ),

            "lightgbm_version": (
                lgb.__version__
            ),

            "model_file": model_filename,
        }

        metadata_path = (
            directory / "metadata.json"
        )

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        return directory


    # =================================================
    # LOAD MODEL
    # =================================================

    @classmethod
    def load(
        cls,
        directory,
    ):

        directory = Path(directory)

        metadata_path = (
            directory / "metadata.json"
        )

        metadata = json.loads(
            metadata_path.read_text(
                encoding="utf-8"
            )
        )

        # ---------------------------------------------
        # Validate model contract
        # ---------------------------------------------

        if metadata["version"] != MODEL_VERSION:

            raise ValueError(
                "Incompatible survival model version"
            )

        if metadata["model_type"] != (
            "discrete_time_survival"
        ):

            raise ValueError(
                "Invalid survival model type"
            )

        if metadata["target"] != "confirmation":

            raise ValueError(
                "Invalid survival target"
            )

        if metadata["quantiles"] != list(
            QUANTILES
        ):

            raise ValueError(
                "Quantile contract mismatch"
            )

        if metadata["feature_columns"] != list(
            SURVIVAL_FEATURE_COLUMNS
        ):

            raise ValueError(
                "Survival feature contract mismatch"
            )

        if metadata["model_file"] != (
            "hazard_model.txt"
        ):

            raise ValueError(
                "Invalid hazard model filename"
            )

        # ---------------------------------------------
        # Reconstruct model configuration
        # ---------------------------------------------

        instance = cls(

            horizon=metadata["horizon"],

            params=metadata["params"],

            min_train_events=(
                metadata["min_train_events"]
            ),

            min_validation_events=(
                metadata["min_validation_events"]
            ),

            early_stopping_rounds=(
                metadata["early_stopping_rounds"]
            ),

            max_expanded_rows=(
                metadata["max_expanded_rows"]
            ),
        )

        # ---------------------------------------------
        # Load trained LightGBM booster
        # ---------------------------------------------

        model_path = (
            directory / metadata["model_file"]
        )

        booster = lgb.Booster(
            model_file=str(model_path)
        )

        if booster.feature_name() != list(
            SURVIVAL_FEATURE_COLUMNS
        ):

            raise ValueError(
                "Booster feature contract mismatch"
            )

        training_info = metadata[
            "training_info"
        ]

        if (
            training_info["horizon"]
            != instance.horizon
        ):

            raise ValueError(
                "Training horizon mismatch"
            )

        best_iteration = training_info[
            "best_iteration"
        ]

        if (
            not isinstance(
                best_iteration,
                int,
            )
            or best_iteration < 1
            or best_iteration
            > booster.current_iteration()
        ):

            raise ValueError(
                "Invalid saved best iteration"
            )

        instance.model = booster

        instance.training_info = (
            training_info
        )

        return instance
