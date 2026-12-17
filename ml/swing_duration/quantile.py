
from __future__ import annotations

import json
from inspect import signature
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.swing_duration.features import (
    FEATURE_COLUMNS,
)

from ml.swing_duration.dataset import (
    duration_masks,
    event_balanced_weights,
)

from ml.swing_duration.baseline import (
    DURATION_TARGETS,
)


# =====================================================
# CONFIGURATION
# =====================================================

MODEL_VERSION = "1.0.0"

QUANTILES = (
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
)

DEFAULT_PARAMS = {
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
# FEATURE VALIDATION
# =====================================================

def make_feature_matrix(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a point-in-time feature matrix using
    only explicitly approved feature columns.
    """

    missing = [
        name
        for name in FEATURE_COLUMNS
        if name not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    matrix = frame.loc[
        :, list(FEATURE_COLUMNS)
    ].astype(float)

    if not np.isfinite(
        matrix.to_numpy()
    ).all():
        raise ValueError(
            "Non-finite model features"
        )

    return matrix


# =====================================================
# QUANTILE CROSSING CORRECTION
# =====================================================

def enforce_quantile_order(
    predictions,
    horizon: int,
) -> np.ndarray:
    """
    Clip duration predictions to the valid
    forecast horizon and correct quantile crossing.
    """

    if horizon < 1:
        raise ValueError("Invalid horizon")

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    if (
        predictions.ndim != 2
        or predictions.shape[1] != len(QUANTILES)
    ):
        raise ValueError(
            "Invalid prediction shape"
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Non-finite predictions"
        )

    predictions = np.clip(
        predictions,
        1.0,
        float(horizon),
    )

    predictions = np.sort(
        predictions,
        axis=1,
    )

    return predictions


def quantile_crossing_rate(
    predictions,
) -> float:
    """
    Return the fraction of prediction rows
    containing at least one quantile crossing.
    """

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    if (
        predictions.ndim != 2
        or predictions.shape[1] != len(QUANTILES)
        or len(predictions) == 0
    ):
        raise ValueError(
            "Invalid prediction shape"
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Non-finite predictions"
        )

    crossing = (
        np.diff(
            predictions,
            axis=1,
        ) < 0
    ).any(axis=1)

    return float(crossing.mean())


# =====================================================
# LIGHTGBM API COMPATIBILITY
# =====================================================


def fit_lightgbm_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    train_weights=None,
    val_weights=None,
    callbacks=None,
):
    """
    Train LightGBM using either the newer
    eval_X/eval_y API or the legacy eval_set API.
    """

    fit_parameters = signature(
        model.fit
    ).parameters

    fit_kwargs = {
        "eval_metric": "quantile",
        "callbacks": (
            callbacks
            if callbacks is not None
            else []
        ),
    }

    y_train = np.asarray(
        y_train,
        dtype=float,
    ).reshape(-1)

    y_val = np.asarray(
        y_val,
        dtype=float,
    ).reshape(-1)

    # Training weights
    if train_weights is not None:

        train_weights = np.asarray(
            train_weights,
            dtype=float,
        ).reshape(-1)

        if len(train_weights) != len(X_train):
            raise ValueError(
                "Training weight length mismatch"
            )

        fit_kwargs["sample_weight"] = train_weights

    # Validation weights
    if val_weights is not None:

        val_weights = np.asarray(
            val_weights,
            dtype=float,
        ).reshape(-1)

        if len(val_weights) != len(X_val):
            raise ValueError(
                "Validation weight length mismatch"
            )

        # IMPORTANT:
        # Both APIs require a list or dict
        # for validation sample weights.
        fit_kwargs["eval_sample_weight"] = [
            val_weights
        ]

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
# LIGHTGBM QUANTILE MODEL
# =====================================================

class DurationQuantileModel:

    def __init__(
        self,
        target: str,
        horizon: int,
        params: dict | None = None,
        min_train_events: int = 100,
        min_validation_events: int = 30,
        early_stopping_rounds: int = 50,
        event_balanced: bool = True,
    ):

        if target not in DURATION_TARGETS:
            raise ValueError(
                "Unknown duration target"
            )

        if (
            not isinstance(
                horizon,
                (int, np.integer),
            )
            or horizon < 1
        ):
            raise ValueError(
                "Invalid horizon"
            )

        if (
            min_train_events < 1
            or min_validation_events < 1
            or early_stopping_rounds < 1
        ):
            raise ValueError(
                "Invalid training requirements"
            )

        self.target = target

        self.target_column = (
            DURATION_TARGETS[target]
        )

        self.horizon = int(horizon)

        self.params = DEFAULT_PARAMS.copy()

        if params:
            self.params.update(params)

        # Prevent accidental objective override.

        self.params.pop("objective", None)
        self.params.pop("alpha", None)
        self.params.pop("metric", None)

        self.min_train_events = int(
            min_train_events
        )

        self.min_validation_events = int(
            min_validation_events
        )

        self.early_stopping_rounds = int(
            early_stopping_rounds
        )

        self.event_balanced = bool(
            event_balanced
        )

        self.models = {}

        self.training_info = {}


    # =================================================
    # TRAINING DATA VALIDATION
    # =================================================

    def _validate_subset(
        self,
        frame,
        name,
        minimum_events,
    ):

        if frame.empty:
            raise ValueError(
                f"Empty {name} dataset"
            )

        required = [
            "event",
            "event_id",
            "bar_index",
            "label_end",
            self.target_column,
        ]

        if self.target == "pivot":

            required.append(
                "pivot_is_future"
            )

        missing = [
            column
            for column in required
            if column not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"Missing {name} columns: {missing}"
            )

        if not frame["event"].eq(1).all():
            raise ValueError(
                f"Invalid events in {name}"
            )

        if (
            frame["event_id"].isna().any()
            or frame["event_id"].lt(0).any()
        ):
            raise ValueError(
                f"Invalid event IDs in {name}"
            )

        unique_events = int(
            frame["event_id"].nunique()
        )

        if unique_events < minimum_events:

            raise ValueError(
                f"Insufficient unique {name} events: "
                f"{unique_events} < {minimum_events}"
            )

        y = frame[
            self.target_column
        ].to_numpy(dtype=float)

        if (
            not np.isfinite(y).all()
            or (y < 1).any()
            or (y > self.horizon).any()
            or (y != np.floor(y)).any()
        ):
            raise ValueError(
                f"Invalid {name} duration targets"
            )

        if self.target == "pivot":

            if not frame[
                "pivot_is_future"
            ].eq(True).all():

                raise ValueError(
                    "Pivot training requires "
                    "future pivots only"
                )

        bar_indices = frame[
            "bar_index"
        ].to_numpy(dtype=float)

        label_ends = frame[
            "label_end"
        ].to_numpy(dtype=float)

        if (
            not np.isfinite(bar_indices).all()
            or not np.isfinite(label_ends).all()
        ):
            raise ValueError(
                f"Invalid {name} temporal indices"
            )

        if (label_ends <= bar_indices).any():

            raise ValueError(
                f"Invalid {name} label end"
            )

        return y, unique_events


    # =================================================
    # TRAINING
    # =================================================

    def fit(
        self,
        train_frame,
        validation_frame,
        verbose=True,
    ):

        # ---------------------------------------------
        # Validate targets
        # ---------------------------------------------

        y_train, train_events = (
            self._validate_subset(
                train_frame,
                "training",
                self.min_train_events,
            )
        )

        y_val, val_events = (
            self._validate_subset(
                validation_frame,
                "validation",
                self.min_validation_events,
            )
        )

        # ---------------------------------------------
        # Chronological leakage protection
        # ---------------------------------------------

        if (
            train_frame["label_end"].max()
            >= validation_frame["bar_index"].min()
        ):
            raise ValueError(
                "Training labels overlap "
                "validation period"
            )

        # ---------------------------------------------
        # Structural event leakage protection
        # ---------------------------------------------

        overlap = set(
            train_frame["event_id"]
        ).intersection(
            validation_frame["event_id"]
        )

        if overlap:
            raise ValueError(
                "Training and validation "
                "event overlap"
            )

        # ---------------------------------------------
        # Feature matrices
        # ---------------------------------------------

        X_train = make_feature_matrix(
            train_frame
        )

        X_val = make_feature_matrix(
            validation_frame
        )

        # ---------------------------------------------
        # Event-balanced weights
        # ---------------------------------------------

        train_weights = (
            event_balanced_weights(train_frame)
            if self.event_balanced
            else None
        )

        val_weights = (
            event_balanced_weights(
                validation_frame
            )
            if self.event_balanced
            else None
        )

        if train_weights is not None:

            train_weights = np.asarray(
                train_weights,
                dtype=float,
            ).reshape(-1)

            if (
                len(train_weights) != len(X_train)
                or not np.isfinite(
                    train_weights
                ).all()
                or (train_weights <= 0).any()
            ):
                raise ValueError(
                    "Invalid training weights"
                )

        if val_weights is not None:

            val_weights = np.asarray(
                val_weights,
                dtype=float,
            ).reshape(-1)

            if (
                len(val_weights) != len(X_val)
                or not np.isfinite(
                    val_weights
                ).all()
                or (val_weights <= 0).any()
            ):
                raise ValueError(
                    "Invalid validation weights"
                )

        models = {}

        quantile_info = {}

        # ---------------------------------------------
        # Training summary
        # ---------------------------------------------

        if verbose:

            print(
                "\n" + "=" * 70,
                flush=True,
            )

            print(
                f"TRAINING SWING DURATION: "
                f"{self.target.upper()}",
                flush=True,
            )

            print(
                "=" * 70,
                flush=True,
            )

            print(
                f"LightGBM version: "
                f"{lgb.__version__}",
                flush=True,
            )

            print(
                f"Horizon: {self.horizon}",
                flush=True,
            )

            print(
                f"Features: {X_train.shape[1]}",
                flush=True,
            )

            print(
                f"Training rows: "
                f"{len(X_train):,}",
                flush=True,
            )

            print(
                f"Training events: "
                f"{train_events:,}",
                flush=True,
            )

            print(
                f"Validation rows: "
                f"{len(X_val):,}",
                flush=True,
            )

            print(
                f"Validation events: "
                f"{val_events:,}",
                flush=True,
            )

            print(
                f"Event-balanced: "
                f"{self.event_balanced}",
                flush=True,
            )

        # ---------------------------------------------
        # Train independent quantile regressors
        # ---------------------------------------------

        for i, quantile in enumerate(
            QUANTILES,
            start=1,
        ):

            quantile_name = (
                f"Q{round(quantile * 100):02d}"
            )

            if verbose:

                print(
                    f"\n[{i}/{len(QUANTILES)}] "
                    f"Training {quantile_name}",
                    flush=True,
                )

            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=quantile,
                metric="quantile",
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

            # -----------------------------------------
            # FIXED LIGHTGBM VALIDATION API
            # -----------------------------------------

            fit_lightgbm_model(
                model=model,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                train_weights=train_weights,
                val_weights=val_weights,
                callbacks=callbacks,
            )

            models[quantile] = (
                model.booster_
            )

            best_iteration = int(
                model.best_iteration_
                or model.booster_.current_iteration()
            )

            quantile_info[str(quantile)] = {

                "best_iteration": (
                    best_iteration
                ),

                "best_score": {
                    name: {
                        metric: float(score)
                        for metric, score
                        in metrics.items()
                    }
                    for name, metrics
                    in model.best_score_.items()
                },
            }

            if verbose:

                print(
                    f"{quantile_name} completed. "
                    f"Best iteration: "
                    f"{best_iteration}",
                    flush=True,
                )

        # ---------------------------------------------
        # Store trained models
        # ---------------------------------------------

        self.models = models

        self.training_info = {

            "train_rows": int(
                len(train_frame)
            ),

            "validation_rows": int(
                len(validation_frame)
            ),

            "train_events": train_events,

            "validation_events": val_events,

            "quantile_models": quantile_info,
        }

        # ---------------------------------------------
        # Measure raw quantile crossing
        # ---------------------------------------------

        raw_predictions = self.predict_raw(
            validation_frame
        )

        self.training_info[
            "validation_crossing_rate"
        ] = quantile_crossing_rate(
            raw_predictions
        )

        if verbose:

            crossing_rate = self.training_info[
                "validation_crossing_rate"
            ]

            print(
                "\n" + "=" * 70,
                flush=True,
            )

            print(
                "TRAINING COMPLETED",
                flush=True,
            )

            print(
                f"Models trained: "
                f"{len(self.models)}",
                flush=True,
            )

            print(
                f"Quantile crossing rate: "
                f"{crossing_rate:.2%}",
                flush=True,
            )

            print(
                "=" * 70,
                flush=True,
            )

        return self


    # =================================================
    # RAW PREDICTIONS
    # =================================================

    def predict_raw(
        self,
        frame,
    ) -> np.ndarray:
        """
        Return independent quantile predictions
        before clipping and crossing correction.
        """

        if set(self.models) != set(QUANTILES):

            raise RuntimeError(
                "Quantile models are not fitted"
            )

        X = make_feature_matrix(frame)

        if len(X) == 0:

            return np.empty(
                (0, len(QUANTILES)),
                dtype=float,
            )

        predictions = []

        for quantile in QUANTILES:

            booster = self.models[
                quantile
            ]

            model_info = (
                self.training_info
                .get("quantile_models", {})
                .get(str(quantile), {})
            )

            best_iteration = model_info.get(
                "best_iteration"
            )

            prediction = booster.predict(
                X,
                num_iteration=best_iteration,
            )

            predictions.append(
                np.asarray(
                    prediction,
                    dtype=float,
                )
            )

        result = np.column_stack(
            predictions
        )

        if not np.isfinite(result).all():

            raise ValueError(
                "Non-finite model predictions"
            )

        return result


    # =================================================
    # CORRECTED PREDICTIONS
    # =================================================

    def predict(
        self,
        frame,
    ) -> np.ndarray:
        """
        Return valid, ordered duration quantiles.
        """

        raw = self.predict_raw(
            frame
        )

        return enforce_quantile_order(
            raw,
            self.horizon,
        )


    def predict_frame(
        self,
        frame,
    ) -> pd.DataFrame:
        """
        Return predictions as a DataFrame while
        preserving the original row index.
        """

        predictions = self.predict(
            frame
        )

        columns = [
            f"q{round(q * 100):02d}"
            for q in QUANTILES
        ]

        return pd.DataFrame(
            predictions,
            columns=columns,
            index=frame.index,
        )


    # =================================================
    # MODEL PERSISTENCE
    # =================================================

    def save(
        self,
        directory,
    ):

        if set(self.models) != set(QUANTILES):

            raise RuntimeError(
                "Model not fitted"
            )

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        files = {}

        for quantile in QUANTILES:

            filename = (
                f"q{round(quantile * 100):02d}.txt"
            )

            model_info = (
                self.training_info
                .get("quantile_models", {})
                .get(str(quantile), {})
            )

            best_iteration = model_info.get(
                "best_iteration"
            )

            self.models[
                quantile
            ].save_model(
                str(directory / filename),
                num_iteration=best_iteration,
            )

            files[str(quantile)] = (
                filename
            )

        metadata = {

            "version": MODEL_VERSION,

            "target": self.target,

            "horizon": self.horizon,

            "quantiles": list(
                QUANTILES
            ),

            "feature_columns": list(
                FEATURE_COLUMNS
            ),

            "params": self.params,

            "event_balanced": (
                self.event_balanced
            ),

            "min_train_events": (
                self.min_train_events
            ),

            "min_validation_events": (
                self.min_validation_events
            ),

            "early_stopping_rounds": (
                self.early_stopping_rounds
            ),

            "training_info": (
                self.training_info
            ),

            "lightgbm_version": (
                lgb.__version__
            ),

            "files": files,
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
    # LOAD TRAINED MODELS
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

        if metadata["version"] != MODEL_VERSION:

            raise ValueError(
                "Incompatible model version"
            )

        if metadata["quantiles"] != list(
            QUANTILES
        ):

            raise ValueError(
                "Quantile contract mismatch"
            )

        if metadata["feature_columns"] != list(
            FEATURE_COLUMNS
        ):

            raise ValueError(
                "Feature contract mismatch"
            )

        instance = cls(

            target=metadata["target"],

            horizon=metadata["horizon"],

            params=metadata["params"],

            event_balanced=(
                metadata["event_balanced"]
            ),

            min_train_events=(
                metadata["min_train_events"]
            ),

            min_validation_events=(
                metadata["min_validation_events"]
            ),

            early_stopping_rounds=(
                metadata["early_stopping_rounds"]
            ),
        )

        for quantile in QUANTILES:

            filename = metadata["files"][
                str(quantile)
            ]

            model_path = (
                directory / filename
            )

            booster = lgb.Booster(
                model_file=str(model_path)
            )

            if booster.feature_name() != list(
                FEATURE_COLUMNS
            ):

                raise ValueError(
                    "Booster feature mismatch"
                )

            instance.models[
                quantile
            ] = booster

        instance.training_info = (
            metadata["training_info"]
        )

        return instance


# =====================================================
# SINGLE-SCALE TRAINING
# =====================================================

def fit_scale_quantile_models(
    frame,
    horizon,
    params=None,
    min_train_events=100,
    min_validation_events=30,
    verbose=True,
):
    """
    Train both pivot-duration and confirmation-
    duration quantile models for one swing scale.
    """

    if "duration_features_ready" not in frame:

        raise ValueError(
            "Duration features have not "
            "been prepared"
        )

    masks = duration_masks(frame)

    result = {}

    targets = (
        "pivot",
        "confirmation",
    )

    for i, target in enumerate(
        targets,
        start=1,
    ):

        if verbose:

            print(
                f"\n[{i}/{len(targets)}] "
                f"Preparing {target} model",
                flush=True,
            )

        train_frame = frame.loc[
            masks["train"][target]
        ].copy()

        validation_frame = frame.loc[
            masks["validation"][target]
        ].copy()

        model = DurationQuantileModel(

            target=target,

            horizon=horizon,

            params=params,

            min_train_events=(
                min_train_events
            ),

            min_validation_events=(
                min_validation_events
            ),
        )

        model.fit(
            train_frame,
            validation_frame,
            verbose=verbose,
        )

        result[target] = model

    return result
