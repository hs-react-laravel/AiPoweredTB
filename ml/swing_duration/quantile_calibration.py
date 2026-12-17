
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


MODEL_VERSION = "1.0.0"

QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)

INTERVALS = {
    "50": (1, 3, 0.50),
    "80": (0, 4, 0.80),
}

DEFAULT_MIN_OBSERVATIONS = 100
DEFAULT_MIN_EVENTS = 30


# =====================================================
# VALIDATION
# =====================================================

def validate_horizon(horizon):

    if (
        isinstance(horizon, (bool, np.bool_))
        or not isinstance(horizon, (int, np.integer))
        or horizon < 1
    ):
        raise ValueError("Invalid horizon")

    return int(horizon)


def validate_predictions(
    predictions,
    horizon=None,
    require_order=True,
):

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    if (
        predictions.ndim != 2
        or predictions.shape[1] != len(QUANTILES)
        or len(predictions) == 0
        or not np.isfinite(predictions).all()
    ):
        raise ValueError(
            "Invalid quantile predictions"
        )

    if horizon is not None:

        horizon = validate_horizon(horizon)

        if (
            (predictions < 1).any()
            or (predictions > horizon).any()
        ):
            raise ValueError(
                "Predictions outside duration bounds"
            )

    if require_order:

        if (
            np.diff(predictions, axis=1)
            < -1e-12
        ).any():

            raise ValueError(
                "Quantile crossing detected"
            )

    return predictions


def validate_targets(
    targets,
    n,
    horizon,
):

    targets = np.asarray(
        targets,
        dtype=float,
    )

    if (
        targets.shape != (n,)
        or not np.isfinite(targets).all()
        or (targets < 1).any()
        or (targets > horizon).any()
        or (targets != np.floor(targets)).any()
    ):
        raise ValueError(
            "Invalid duration targets"
        )

    return targets


def validate_weights(weights, n):

    if weights is None:
        return np.ones(n, dtype=float)

    weights = np.asarray(
        weights,
        dtype=float,
    )

    if (
        weights.shape != (n,)
        or not np.isfinite(weights).all()
        or (weights <= 0).any()
    ):
        raise ValueError("Invalid weights")

    return weights


def validate_event_ids(event_ids, n):

    event_ids = np.asarray(
        event_ids,
        dtype=float,
    )

    if (
        event_ids.shape != (n,)
        or not np.isfinite(event_ids).all()
        or (event_ids < 0).any()
        or (event_ids != np.floor(event_ids)).any()
    ):
        raise ValueError("Invalid event IDs")

    return event_ids.astype(np.int64)


def validate_probability(q):

    q = float(q)

    if not np.isfinite(q) or not 0 < q < 1:
        raise ValueError("Invalid quantile")

    return q


# =====================================================
# EVENT-BALANCED WEIGHTS
# =====================================================

def event_balanced_weights(event_ids):

    event_ids = validate_event_ids(
        event_ids,
        len(event_ids),
    )

    if len(event_ids) == 0:
        raise ValueError("Empty event IDs")

    _, inverse, counts = np.unique(
        event_ids,
        return_inverse=True,
        return_counts=True,
    )

    weights = 1.0 / counts[inverse]

    return weights / weights.mean()


def effective_sample_size(weights):

    weights = np.asarray(
        weights,
        dtype=float,
    )

    denominator = np.sum(weights ** 2)

    if denominator <= 0:
        return 0.0

    return float(
        weights.sum() ** 2 / denominator
    )


# =====================================================
# WEIGHTED QUANTILES
# =====================================================

def weighted_quantile(
    values,
    q,
    weights=None,
):

    q = validate_probability(q)

    values = np.asarray(
        values,
        dtype=float,
    )

    if (
        values.ndim != 1
        or len(values) == 0
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "Invalid quantile values"
        )

    weights = validate_weights(
        weights,
        len(values),
    )

    order = np.argsort(
        values,
        kind="stable",
    )

    sorted_values = values[order]

    sorted_weights = weights[order]

    cumulative = np.cumsum(
        sorted_weights
    )

    cutoff = q * cumulative[-1]

    index = np.searchsorted(
        cumulative,
        cutoff,
        side="left",
    )

    index = min(
        index,
        len(sorted_values) - 1,
    )

    return float(
        sorted_values[index]
    )


# =====================================================
# QUANTILE ORDERING
# =====================================================

def quantile_crossing_rate(predictions):

    predictions = validate_predictions(
        predictions,
        require_order=False,
    )

    crossed = (
        np.diff(predictions, axis=1)
        < -1e-12
    ).any(axis=1)

    return float(crossed.mean())


def enforce_quantile_order(
    predictions,
    horizon,
):

    predictions = validate_predictions(
        predictions,
        require_order=False,
    )

    horizon = validate_horizon(horizon)

    clipped = np.clip(
        predictions,
        1.0,
        float(horizon),
    )

    return np.sort(
        clipped,
        axis=1,
    )


# =====================================================
# PINBALL LOSS
# =====================================================

def pinball_loss(
    targets,
    predictions,
    q,
    weights=None,
):

    q = validate_probability(q)

    targets = np.asarray(
        targets,
        dtype=float,
    )

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    if (
        targets.ndim != 1
        or targets.shape != predictions.shape
        or len(targets) == 0
        or not np.isfinite(targets).all()
        or not np.isfinite(predictions).all()
    ):
        raise ValueError(
            "Invalid pinball inputs"
        )

    weights = validate_weights(
        weights,
        len(targets),
    )

    errors = targets - predictions

    losses = np.maximum(
        q * errors,
        (q - 1.0) * errors,
    )

    return float(
        np.average(
            losses,
            weights=weights,
        )
    )


# =====================================================
# INTERVAL EVALUATION
# =====================================================

def interval_metrics(
    targets,
    lower,
    upper,
    nominal_coverage,
    weights=None,
):

    nominal_coverage = (
        validate_probability(
            nominal_coverage
        )
    )

    targets = np.asarray(
        targets,
        dtype=float,
    )

    lower = np.asarray(
        lower,
        dtype=float,
    )

    upper = np.asarray(
        upper,
        dtype=float,
    )

    if (
        targets.ndim != 1
        or len(targets) == 0
        or targets.shape != lower.shape
        or targets.shape != upper.shape
        or not np.isfinite(targets).all()
        or not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
        or (lower > upper).any()
    ):
        raise ValueError(
            "Invalid prediction intervals"
        )

    weights = validate_weights(
        weights,
        len(targets),
    )

    inside = (
        (targets >= lower)
        & (targets <= upper)
    )

    below = targets < lower

    above = targets > upper

    widths = upper - lower

    alpha = 1.0 - nominal_coverage

    scores = (

        widths

        + (2.0 / alpha)
        * np.maximum(
            lower - targets,
            0.0,
        )

        + (2.0 / alpha)
        * np.maximum(
            targets - upper,
            0.0,
        )
    )

    coverage = float(
        np.average(
            inside,
            weights=weights,
        )
    )

    return {

        "nominal_coverage": (
            nominal_coverage
        ),

        "coverage": coverage,

        "coverage_gap": (
            coverage - nominal_coverage
        ),

        "absolute_coverage_error": abs(
            coverage - nominal_coverage
        ),

        "mean_width": float(
            np.average(
                widths,
                weights=weights,
            )
        ),

        "median_width": weighted_quantile(
            widths,
            0.50,
            weights,
        ),

        "below_rate": float(
            np.average(
                below,
                weights=weights,
            )
        ),

        "above_rate": float(
            np.average(
                above,
                weights=weights,
            )
        ),

        "interval_score": float(
            np.average(
                scores,
                weights=weights,
            )
        ),

        "observations": len(targets),

        "effective_sample_size": (
            effective_sample_size(weights)
        ),
    }


# =====================================================
# COMPLETE QUANTILE EVALUATION
# =====================================================

def evaluate_quantiles(
    predictions,
    targets,
    horizon,
    weights=None,
):

    horizon = validate_horizon(horizon)

    predictions = validate_predictions(
        predictions,
        horizon=horizon,
    )

    targets = validate_targets(
        targets,
        len(predictions),
        horizon,
    )

    weights = validate_weights(
        weights,
        len(targets),
    )

    quantile_results = {}

    losses = []
    calibration_errors = []

    for index, q in enumerate(QUANTILES):

        predicted = predictions[:, index]

        loss = pinball_loss(
            targets,
            predicted,
            q,
            weights,
        )

        # Duration is discrete.
        #
        # A valid q-quantile satisfies:
        #
        # P(Y < Q) <= q <= P(Y <= Q)
        #
        # Ties must not be treated as
        # automatic calibration failures.

        coverage_lt = float(
            np.average(
                targets < predicted,
                weights=weights,
            )
        )

        coverage_le = float(
            np.average(
                targets <= predicted,
                weights=weights,
            )
        )

        calibration_error = max(
            coverage_lt - q,
            q - coverage_le,
            0.0,
        )

        losses.append(loss)

        calibration_errors.append(
            calibration_error
        )

        quantile_results[str(q)] = {

            "quantile": q,

            "pinball_loss": loss,

            "coverage_lt": coverage_lt,

            "coverage_le": coverage_le,

            "calibration_error": (
                calibration_error
            ),
        }

    median = predictions[:, 2]

    median_mae = float(
        np.average(
            np.abs(targets - median),
            weights=weights,
        )
    )

    intervals = {}

    for name, (
        lower_index,
        upper_index,
        coverage,
    ) in INTERVALS.items():

        intervals[name] = interval_metrics(
            targets=targets,

            lower=predictions[
                :, lower_index
            ],

            upper=predictions[
                :, upper_index
            ],

            nominal_coverage=coverage,

            weights=weights,
        )

    return {

        "observations": len(targets),

        "effective_sample_size": (
            effective_sample_size(weights)
        ),

        "mean_pinball_loss": float(
            np.mean(losses)
        ),

        "mean_quantile_calibration_error": (
            float(
                np.mean(calibration_errors)
            )
        ),

        "median_mae": median_mae,

        "quantile_crossing_rate": (
            quantile_crossing_rate(
                predictions
            )
        ),

        "quantiles": quantile_results,

        "intervals": intervals,
    }


# =====================================================
# CONFORMAL CORRECTION
# =====================================================

def conformal_correction(
    targets,
    lower,
    upper,
    nominal_coverage,
    weights=None,
):

    nominal_coverage = (
        validate_probability(
            nominal_coverage
        )
    )

    targets = np.asarray(
        targets,
        dtype=float,
    )

    lower = np.asarray(
        lower,
        dtype=float,
    )

    upper = np.asarray(
        upper,
        dtype=float,
    )

    if (
        targets.ndim != 1
        or len(targets) == 0
        or targets.shape != lower.shape
        or targets.shape != upper.shape
        or not np.isfinite(targets).all()
        or not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
        or (lower > upper).any()
    ):
        raise ValueError(
            "Invalid conformal inputs"
        )

    scores = np.maximum(
        lower - targets,
        targets - upper,
    )

    n = len(scores)

    if weights is None:

        # Standard finite-sample
        # split-conformal rank.

        rank = int(
            np.ceil(
                (n + 1)
                * nominal_coverage
            )
        )

        if rank > n:
            raise ValueError(
                "Insufficient conformal observations"
            )

        correction = np.partition(
            scores,
            rank - 1,
        )[rank - 1]

    else:

        # Event-balanced empirical correction.
        # This is not a formal weighted
        # conformal coverage guarantee.

        correction = weighted_quantile(
            scores,
            nominal_coverage,
            weights,
        )

    # Expansion-only policy.

    return float(
        max(0.0, correction)
    )


# =====================================================
# QUANTILE CALIBRATOR
# =====================================================

class DurationQuantileCalibrator:

    def __init__(
        self,
        horizon,
        target="pivot",
        min_observations=DEFAULT_MIN_OBSERVATIONS,
        min_events=DEFAULT_MIN_EVENTS,
        event_balanced=True,
    ):

        self.horizon = validate_horizon(
            horizon
        )

        if target not in (
            "pivot",
            "confirmation",
        ):
            raise ValueError(
                "Invalid duration target"
            )

        if (
            min_observations < 1
            or min_events < 1
        ):
            raise ValueError(
                "Invalid minimum support"
            )

        self.target = target

        self.min_observations = int(
            min_observations
        )

        self.min_events = int(
            min_events
        )

        self.event_balanced = bool(
            event_balanced
        )

        self.offsets_ = None

        self.interval_corrections_ = None

        self.training_info = {}


    def _require_fitted(self):

        if self.offsets_ is None:

            raise RuntimeError(
                "Quantile calibrator is not fitted"
            )


    def fit(
        self,
        predictions,
        targets,
        event_ids,
    ):

        predictions = validate_predictions(
            predictions,
            horizon=self.horizon,
        )

        targets = validate_targets(
            targets,
            len(predictions),
            self.horizon,
        )

        event_ids = validate_event_ids(
            event_ids,
            len(targets),
        )

        n = len(targets)

        unique_events = len(
            np.unique(event_ids)
        )

        if n < self.min_observations:

            raise ValueError(
                "Insufficient calibration observations"
            )

        if unique_events < self.min_events:

            raise ValueError(
                "Insufficient unique events"
            )

        weights = (

            event_balanced_weights(
                event_ids
            )

            if self.event_balanced

            else None
        )

        offsets = []

        for index, q in enumerate(
            QUANTILES
        ):

            residuals = (

                targets

                - predictions[:, index]
            )

            correction = weighted_quantile(
                residuals,
                q,
                weights,
            )

            offsets.append(correction)

        offsets = np.asarray(
            offsets,
            dtype=float,
        )

        interval_corrections = {}

        # Fit CQR directly on RAW intervals.
        #
        # Residual calibration and CQR are
        # separate candidate methods.
        #
        # Do not fit CQR on residual-adjusted
        # predictions using the same outcomes.

        for name, (
            lower_index,
            upper_index,
            coverage,
        ) in INTERVALS.items():

            correction = conformal_correction(

                targets=targets,

                lower=predictions[
                    :, lower_index
                ],

                upper=predictions[
                    :, upper_index
                ],

                nominal_coverage=coverage,

                weights=weights,
            )

            interval_corrections[name] = (
                correction
            )

        self.offsets_ = offsets

        self.interval_corrections_ = (
            interval_corrections
        )

        self.training_info = {

            "observations": n,

            "unique_events": unique_events,

            "event_balanced": (
                self.event_balanced
            ),

            "effective_sample_size": (
                effective_sample_size(
                    weights
                    if weights is not None
                    else np.ones(n)
                )
            ),
        }

        return self


    def predict_quantiles(
        self,
        predictions,
    ):

        self._require_fitted()

        predictions = validate_predictions(
            predictions,
            horizon=self.horizon,
        )

        adjusted = (
            predictions + self.offsets_
        )

        return enforce_quantile_order(
            adjusted,
            self.horizon,
        )


    def predict_intervals(
        self,
        predictions,
    ):

        self._require_fitted()

        predictions = validate_predictions(
            predictions,
            horizon=self.horizon,
        )

        result = {}

        for name, (
            lower_index,
            upper_index,
            coverage,
        ) in INTERVALS.items():

            correction = (
                self.interval_corrections_[name]
            )

            lower = np.clip(

                np.floor(
                    predictions[:, lower_index]
                    - correction
                ),

                1,
                self.horizon,
            )

            upper = np.clip(

                np.ceil(
                    predictions[:, upper_index]
                    + correction
                ),

                1,
                self.horizon,
            )

            result[name] = {

                "lower": lower,

                "upper": upper,

                "nominal_coverage": coverage,
            }

        # Ensure the 80% interval contains
        # the entire 50% interval.

        result["80"]["lower"] = np.minimum(
            result["80"]["lower"],
            result["50"]["lower"],
        )

        result["80"]["upper"] = np.maximum(
            result["80"]["upper"],
            result["50"]["upper"],
        )

        return result


    def save(self, path):

        self._require_fitted()

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload = {

            "version": MODEL_VERSION,

            "horizon": self.horizon,

            "target": self.target,

            "quantiles": list(QUANTILES),

            "min_observations": (
                self.min_observations
            ),

            "min_events": self.min_events,

            "event_balanced": (
                self.event_balanced
            ),

            "offsets": (
                self.offsets_.tolist()
            ),

            "interval_corrections": (
                self.interval_corrections_
            ),

            "training_info": (
                self.training_info
            ),
        }

        path.write_text(

            json.dumps(
                payload,
                indent=2,
                allow_nan=False,
            ),

            encoding="utf-8",
        )

        return path


    @classmethod
    def load(cls, path):

        payload = json.loads(

            Path(path).read_text(
                encoding="utf-8"
            )
        )

        if payload["version"] != MODEL_VERSION:

            raise ValueError(
                "Unsupported calibrator version"
            )

        if tuple(
            payload["quantiles"]
        ) != QUANTILES:

            raise ValueError(
                "Quantile configuration mismatch"
            )

        model = cls(

            horizon=payload["horizon"],

            target=payload["target"],

            min_observations=(
                payload["min_observations"]
            ),

            min_events=payload["min_events"],

            event_balanced=(
                payload["event_balanced"]
            ),
        )

        offsets = np.asarray(
            payload["offsets"],
            dtype=float,
        )

        if (
            offsets.shape != (
                len(QUANTILES),
            )

            or not np.isfinite(offsets).all()
        ):

            raise ValueError(
                "Invalid saved offsets"
            )

        corrections = payload[
            "interval_corrections"
        ]

        if set(corrections) != set(INTERVALS):

            raise ValueError(
                "Invalid saved intervals"
            )

        for value in corrections.values():

            if (
                not np.isfinite(value)
                or value < 0
            ):

                raise ValueError(
                    "Invalid interval correction"
                )

        model.offsets_ = offsets

        model.interval_corrections_ = {
            key: float(value)
            for key, value in corrections.items()
        }

        model.training_info = (
            payload["training_info"]
        )

        return model


# =====================================================
# MODEL COMPARISON
# =====================================================

def loss_skill(model_loss, baseline_loss):

    if (
        not np.isfinite(model_loss)
        or not np.isfinite(baseline_loss)
        or baseline_loss <= 0
    ):
        return float("nan")

    return float(
        1.0 - model_loss / baseline_loss
    )


def compare_quantile_calibration(
    raw_predictions,
    targets,
    event_ids,
    calibrator,
):

    raw_predictions = validate_predictions(
        raw_predictions,
        horizon=calibrator.horizon,
    )

    targets = validate_targets(
        targets,
        len(raw_predictions),
        calibrator.horizon,
    )

    event_ids = validate_event_ids(
        event_ids,
        len(targets),
    )

    weights = (

        event_balanced_weights(
            event_ids
        )

        if calibrator.event_balanced

        else None
    )

    calibrated_predictions = (
        calibrator.predict_quantiles(
            raw_predictions
        )
    )

    raw = evaluate_quantiles(

        predictions=raw_predictions,

        targets=targets,

        horizon=calibrator.horizon,

        weights=weights,
    )

    calibrated = evaluate_quantiles(

        predictions=calibrated_predictions,

        targets=targets,

        horizon=calibrator.horizon,

        weights=weights,
    )

    conformal_predictions = (
        calibrator.predict_intervals(
            raw_predictions
        )
    )

    conformal = {}

    for name, interval in (
        conformal_predictions.items()
    ):

        metrics = interval_metrics(

            targets=targets,

            lower=interval["lower"],

            upper=interval["upper"],

            nominal_coverage=(
                interval["nominal_coverage"]
            ),

            weights=weights,
        )

        metrics["interval_score_skill"] = (
            loss_skill(

                metrics["interval_score"],

                raw["intervals"][name][
                    "interval_score"
                ],
            )
        )

        conformal[name] = metrics

    return {

        "target": calibrator.target,

        "horizon": calibrator.horizon,

        "unique_events": len(
            np.unique(event_ids)
        ),

        "raw": raw,

        "residual_calibrated": calibrated,

        "conformal_intervals": conformal,

        "pinball_skill": loss_skill(

            calibrated["mean_pinball_loss"],

            raw["mean_pinball_loss"],
        ),

        "median_mae_skill": loss_skill(

            calibrated["median_mae"],

            raw["median_mae"],
        ),

        "quantile_calibration_improvement": (

            raw[
                "mean_quantile_calibration_error"
            ]

            - calibrated[
                "mean_quantile_calibration_error"
            ]
        ),
    }
