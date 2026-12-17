
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ml.swing_duration.evaluate import (
    validate_weights,
    validate_evaluation_inputs,
)

from ml.swing_duration.survival import (
    validate_hazards,
    hazards_to_event_probability,
)

from ml.swing_duration.ipcw import (
    ipcw_outcomes,
    compare_ipcw_models,
)


MODEL_VERSION = "1.0.0"

DEFAULT_BINS = 10
DEFAULT_MIN_SURVIVAL = 0.10
DEFAULT_MIN_EFFECTIVE_SAMPLE_SIZE = 100


# =====================================================
# VALIDATION
# =====================================================

def validate_probabilities(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    if (
        probabilities.ndim not in (1, 2)
        or probabilities.size == 0
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError("Invalid probabilities")

    return probabilities


def validate_binary_outcomes(outcomes):

    outcomes = np.asarray(outcomes)

    if (
        outcomes.ndim != 1
        or len(outcomes) == 0
        or not np.isin(outcomes, [0, 1]).all()
    ):
        raise ValueError("Invalid binary outcomes")

    return outcomes.astype(float)


def validate_calibration_weights(weights, n):

    if weights is None:
        return np.ones(n, dtype=float)

    weights = np.asarray(
        weights,
        dtype=float,
    )

    if (
        weights.shape != (n,)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):
        raise ValueError(
            "Invalid calibration weights"
        )

    return weights


def validate_bins(n_bins):

    if (
        isinstance(n_bins, (bool, np.bool_))
        or not isinstance(n_bins, (int, np.integer))
        or n_bins < 2
    ):
        raise ValueError("Invalid number of bins")

    return int(n_bins)


def validate_checkpoints(checkpoints, horizon):

    if checkpoints is None:

        return sorted(set([
            1,
            max(1, horizon // 4),
            max(1, horizon // 2),
            max(1, 3 * horizon // 4),
            horizon,
        ]))

    checkpoints = list(checkpoints)

    if not checkpoints:
        raise ValueError("Empty checkpoints")

    for step in checkpoints:

        if (
            isinstance(step, (bool, np.bool_))
            or not isinstance(step, (int, np.integer))
            or not 1 <= step <= horizon
        ):
            raise ValueError("Invalid checkpoint")

    return sorted(set(
        int(step) for step in checkpoints
    ))


def effective_sample_size(weights):

    weights = np.asarray(
        weights,
        dtype=float,
    )

    if (
        weights.ndim != 1
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("Invalid ESS weights")

    denominator = np.sum(weights ** 2)

    if denominator == 0:
        return 0.0

    return float(
        weights.sum() ** 2 / denominator
    )


# =====================================================
# CUMULATIVE PROBABILITY CONVERSION
# =====================================================

def validate_cumulative_probabilities(probabilities):

    probabilities = validate_probabilities(
        probabilities
    )

    if (
        np.diff(
            probabilities,
            axis=-1,
        ) < -1e-12
    ).any():
        raise ValueError(
            "Cumulative probabilities must be monotonic"
        )

    return probabilities


def cumulative_probabilities_to_hazards(
    probabilities,
):
    """
    Convert cumulative event probabilities F(k)
    to discrete hazards:

        h(k) = [F(k) - F(k-1)] / [1 - F(k-1)]

    F(0) = 0 is implicit.
    """

    probabilities = (
        validate_cumulative_probabilities(
            probabilities
        )
    )

    previous = np.concatenate(
        [
            np.zeros(
                probabilities.shape[:-1] + (1,)
            ),
            probabilities[..., :-1],
        ],
        axis=-1,
    )

    numerator = probabilities - previous

    denominator = 1.0 - previous

    hazards = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(probabilities),
        where=denominator > 0,
    )

    return np.clip(hazards, 0.0, 1.0)


# =====================================================
# RELIABILITY DIAGRAM
# =====================================================

def reliability_diagram(
    probabilities,
    outcomes,
    weights=None,
    n_bins=DEFAULT_BINS,
):

    probabilities = validate_probabilities(
        probabilities
    )

    outcomes = validate_binary_outcomes(
        outcomes
    )

    if (
        probabilities.ndim != 1
        or probabilities.shape != outcomes.shape
    ):
        raise ValueError(
            "Prediction and outcome shape mismatch"
        )

    weights = validate_calibration_weights(
        weights,
        len(outcomes),
    )

    n_bins = validate_bins(n_bins)

    # Probability 1 belongs to the last bin.

    bin_ids = np.minimum(
        (probabilities * n_bins).astype(int),
        n_bins - 1,
    )

    total_weight = weights.sum()

    result = []

    for b in range(n_bins):

        mask = (
            (bin_ids == b)
            & (weights > 0)
        )

        w = weights[mask]

        bin_weight = w.sum()

        if bin_weight > 0:

            predicted = float(
                np.average(
                    probabilities[mask],
                    weights=w,
                )
            )

            observed = float(
                np.average(
                    outcomes[mask],
                    weights=w,
                )
            )

            gap = predicted - observed

        else:

            predicted = float("nan")
            observed = float("nan")
            gap = float("nan")

        result.append({

            "bin": b,

            "lower": b / n_bins,

            "upper": (b + 1) / n_bins,

            "count": int(mask.sum()),

            "weight": float(bin_weight),

            "weight_fraction": float(
                bin_weight / total_weight
            ),

            "mean_prediction": predicted,

            "observed_frequency": observed,

            "calibration_gap": gap,

            "effective_sample_size": (
                effective_sample_size(w)
            ),
        })

    return result


# =====================================================
# CALIBRATION METRICS
# =====================================================

def calibration_metrics(
    probabilities,
    outcomes,
    weights=None,
    n_bins=DEFAULT_BINS,
):

    bins = reliability_diagram(
        probabilities,
        outcomes,
        weights=weights,
        n_bins=n_bins,
    )

    populated = [
        row for row in bins
        if row["weight"] > 0
    ]

    ece = sum(
        row["weight_fraction"]
        * abs(row["calibration_gap"])
        for row in populated
    )

    mce = max(
        abs(row["calibration_gap"])
        for row in populated
    )

    bias = sum(
        row["weight_fraction"]
        * row["calibration_gap"]
        for row in populated
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    outcomes = np.asarray(
        outcomes,
        dtype=float,
    )

    weights = validate_calibration_weights(
        weights,
        len(outcomes),
    )

    return {

        "ece": float(ece),

        "mce": float(mce),

        "bias": float(bias),

        "mean_prediction": float(
            np.average(
                probabilities,
                weights=weights,
            )
        ),

        "observed_frequency": float(
            np.average(
                outcomes,
                weights=weights,
            )
        ),

        # Self-normalized weighted Brier score.
        # Not the standard IPCW Brier score.

        "weighted_brier": float(
            np.average(
                (probabilities - outcomes) ** 2,
                weights=weights,
            )
        ),

        "observations": len(outcomes),

        "known_count": int(
            (weights > 0).sum()
        ),

        "effective_sample_size": (
            effective_sample_size(weights)
        ),

        "populated_bins": len(populated),

        "bins": bins,
    }


# =====================================================
# IPCW CALIBRATION AT ONE HORIZON
# =====================================================

def horizon_calibration(
    hazards,
    durations,
    events,
    step,
    censoring,
    weights=None,
    n_bins=DEFAULT_BINS,
    min_survival=DEFAULT_MIN_SURVIVAL,
    min_effective_sample_size=1,
):

    hazards, durations, events = (
        validate_evaluation_inputs(
            hazards,
            durations,
            events,
        )
    )

    horizon = hazards.shape[1]

    if censoring.horizon != horizon:
        raise ValueError(
            "Censoring horizon mismatch"
        )

    step = validate_checkpoints(
        [step],
        horizon,
    )[0]

    n_bins = validate_bins(n_bins)

    if (
        not np.isfinite(min_effective_sample_size)
        or min_effective_sample_size < 1
    ):
        raise ValueError(
            "Invalid effective sample size"
        )

    base_weights = validate_weights(
        weights,
        len(durations),
    )

    outcomes, censor_weights, supported = (
        ipcw_outcomes(
            durations=durations,
            events=events,
            step=step,
            censoring=censoring,
            min_survival=min_survival,
        )
    )

    combined = (
        base_weights * censor_weights
    )

    ess = effective_sample_size(combined)

    if (
        not supported
        or combined.sum() <= 0
        or ess < min_effective_sample_size
    ):

        return {

            "step": step,

            "supported": False,

            "ece": float("nan"),

            "mce": float("nan"),

            "bias": float("nan"),

            "effective_sample_size": ess,

            "bins": [],
        }

    probabilities = (
        hazards_to_event_probability(
            hazards
        )[:, step - 1]
    )

    result = calibration_metrics(
        probabilities,
        outcomes,
        weights=combined,
        n_bins=n_bins,
    )

    result["step"] = step
    result["supported"] = True

    return result


# =====================================================
# SHARED ISOTONIC CALIBRATOR
# =====================================================

class SurvivalProbabilityCalibrator:
    """
    Shared monotonic probability mapping.

    One calibrator per swing scale.

    Fit on dedicated calibration observations,
    never on final test observations.
    """

    def __init__(
        self,
        horizon,
        min_survival=DEFAULT_MIN_SURVIVAL,
        min_effective_sample_size=(
            DEFAULT_MIN_EFFECTIVE_SAMPLE_SIZE
        ),
        min_observations=100,
        min_class_count=20,
    ):

        if (
            isinstance(horizon, (bool, np.bool_))
            or not isinstance(
                horizon, (int, np.integer)
            )
            or horizon < 1
        ):
            raise ValueError("Invalid horizon")

        if not 0 < min_survival <= 1:
            raise ValueError(
                "Invalid minimum survival"
            )

        if (
            not np.isfinite(min_effective_sample_size)
            or min_effective_sample_size < 1
        ):
            raise ValueError(
                "Invalid effective sample size"
            )

        if min_observations < 1:
            raise ValueError(
                "Invalid minimum observations"
            )

        if min_class_count < 1:
            raise ValueError(
                "Invalid minimum class count"
            )

        self.horizon = int(horizon)

        self.min_survival = float(
            min_survival
        )

        self.min_effective_sample_size = float(
            min_effective_sample_size
        )

        self.min_observations = int(
            min_observations
        )

        self.min_class_count = int(
            min_class_count
        )

        self.x_thresholds_ = None
        self.y_thresholds_ = None
        self.training_info = {}

    def _require_fitted(self):

        if self.x_thresholds_ is None:
            raise RuntimeError(
                "Calibrator is not fitted"
            )

    def fit(
        self,
        hazards,
        durations,
        events,
        censoring,
        weights=None,
        checkpoints=None,
    ):

        hazards, durations, events = (
            validate_evaluation_inputs(
                hazards,
                durations,
                events,
            )
        )

        if hazards.shape[1] != self.horizon:
            raise ValueError(
                "Prediction horizon mismatch"
            )

        if censoring.horizon != self.horizon:
            raise ValueError(
                "Censoring horizon mismatch"
            )

        n = len(durations)

        if n < self.min_observations:
            raise ValueError(
                "Insufficient calibration observations"
            )

        base_weights = validate_weights(
            weights,
            n,
        )

        checkpoints = validate_checkpoints(
            checkpoints,
            self.horizon,
        )

        probabilities = (
            hazards_to_event_probability(
                hazards
            )
        )

        pooled_x = []
        pooled_y = []
        pooled_w = []

        checkpoint_info = []

        used_observations = np.zeros(
            n,
            dtype=bool,
        )

        positive_observations = np.zeros(
            n,
            dtype=bool,
        )

        negative_observations = np.zeros(
            n,
            dtype=bool,
        )

        for step in checkpoints:

            outcomes, censor_weights, supported = (
                ipcw_outcomes(
                    durations=durations,
                    events=events,
                    step=step,
                    censoring=censoring,
                    min_survival=self.min_survival,
                )
            )

            combined = (
                base_weights * censor_weights
            )

            ess = effective_sample_size(
                combined
            )

            valid = combined > 0

            if (
                not supported
                or not valid.any()
                or ess < self.min_effective_sample_size
            ):
                raise ValueError(
                    f"Unsupported calibration step: {step}"
                )

            used_observations |= valid

            positive_observations |= (
                valid & (outcomes == 1)
            )

            negative_observations |= (
                valid & (outcomes == 0)
            )

            x = probabilities[
                valid,
                step - 1,
            ]

            y = outcomes[valid]

            w = combined[valid]

            # Give each selected checkpoint
            # equal total influence.

            w = w / w.sum()

            pooled_x.append(x)
            pooled_y.append(y)
            pooled_w.append(w)

            checkpoint_info.append({

                "step": step,

                "known_count": int(
                    valid.sum()
                ),

                "effective_sample_size": ess,
            })

        if (
            used_observations.sum()
            < self.min_observations
        ):
            raise ValueError(
                "Insufficient supported observations"
            )

        if (
            positive_observations.sum()
            < self.min_class_count

            or negative_observations.sum()
            < self.min_class_count
        ):
            raise ValueError(
                "Insufficient calibration class support"
            )

        x = np.concatenate(pooled_x)
        y = np.concatenate(pooled_y)
        w = np.concatenate(pooled_w)

        if np.unique(x).size < 2:
            raise ValueError(
                "Insufficient distinct probabilities"
            )

        estimator = IsotonicRegression(
            y_min=0.0,
            y_max=1.0,
            increasing=True,
            out_of_bounds="clip",
        )

        estimator.fit(
            x,
            y,
            sample_weight=w,
        )

        self.x_thresholds_ = np.asarray(
            estimator.X_thresholds_,
            dtype=float,
        )

        self.y_thresholds_ = np.asarray(
            estimator.y_thresholds_,
            dtype=float,
        )

        self.training_info = {

            "observations": n,

            "supported_observations": int(
                used_observations.sum()
            ),

            "positive_observations": int(
                positive_observations.sum()
            ),

            "negative_observations": int(
                negative_observations.sum()
            ),

            "pooled_rows": len(x),

            "checkpoints": checkpoint_info,

            "thresholds": len(
                self.x_thresholds_
            ),
        }

        return self

    def transform_probabilities(
        self,
        probabilities,
    ):

        self._require_fitted()

        probabilities = (
            validate_cumulative_probabilities(
                probabilities
            )
        )

        if (
            probabilities.shape[-1]
            != self.horizon
        ):
            raise ValueError(
                "Prediction horizon mismatch"
            )

        calibrated = np.interp(
            probabilities,
            self.x_thresholds_,
            self.y_thresholds_,
        )

        calibrated = np.clip(
            calibrated,
            0.0,
            1.0,
        )

        return np.maximum.accumulate(
            calibrated,
            axis=-1,
        )

    def predict_probabilities(
        self,
        hazards,
    ):

        hazards = validate_hazards(
            hazards
        )

        probabilities = (
            hazards_to_event_probability(
                hazards
            )
        )

        return self.transform_probabilities(
            probabilities
        )

    def predict_hazards(
        self,
        hazards,
    ):

        probabilities = (
            self.predict_probabilities(
                hazards
            )
        )

        return (
            cumulative_probabilities_to_hazards(
                probabilities
            )
        )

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

            "min_survival": self.min_survival,

            "min_effective_sample_size": (
                self.min_effective_sample_size
            ),

            "min_observations": (
                self.min_observations
            ),

            "min_class_count": (
                self.min_class_count
            ),

            "x_thresholds": (
                self.x_thresholds_.tolist()
            ),

            "y_thresholds": (
                self.y_thresholds_.tolist()
            ),

            "training_info": self.training_info,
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
                "Unsupported calibration version"
            )

        model = cls(

            horizon=payload["horizon"],

            min_survival=(
                payload["min_survival"]
            ),

            min_effective_sample_size=(
                payload["min_effective_sample_size"]
            ),

            min_observations=(
                payload["min_observations"]
            ),

            min_class_count=(
                payload["min_class_count"]
            ),
        )

        x = validate_probabilities(
            payload["x_thresholds"]
        )

        y = validate_probabilities(
            payload["y_thresholds"]
        )

        if (
            x.ndim != 1
            or y.ndim != 1
            or x.shape != y.shape
            or len(x) < 2
            or (np.diff(x) <= 0).any()
            or (np.diff(y) < 0).any()
        ):
            raise ValueError(
                "Invalid calibration thresholds"
            )

        model.x_thresholds_ = x
        model.y_thresholds_ = y

        model.training_info = (
            payload["training_info"]
        )

        return model


# =====================================================
# RAW VS CALIBRATED EVALUATION
# =====================================================

def compare_calibration(
    raw_hazards,
    calibrated_hazards,
    durations,
    events,
    censoring,
    weights=None,
    checkpoints=None,
    n_bins=DEFAULT_BINS,
    min_survival=DEFAULT_MIN_SURVIVAL,
    min_effective_sample_size=1,
    evaluation_horizon=None,
):

    raw_hazards = validate_hazards(
        raw_hazards
    )

    calibrated_hazards = validate_hazards(
        calibrated_hazards
    )

    if (
        raw_hazards.ndim != 2
        or raw_hazards.shape
        != calibrated_hazards.shape
    ):
        raise ValueError(
            "Calibration comparison shape mismatch"
        )

    horizon = raw_hazards.shape[1]

    checkpoints = validate_checkpoints(
        checkpoints,
        horizon,
    )

    results = {}

    ece_improvements = []

    for step in checkpoints:

        common_kwargs = {

            "durations": durations,

            "events": events,

            "step": step,

            "censoring": censoring,

            "weights": weights,

            "n_bins": n_bins,

            "min_survival": min_survival,

            "min_effective_sample_size": (
                min_effective_sample_size
            ),
        }

        raw = horizon_calibration(
            hazards=raw_hazards,
            **common_kwargs,
        )

        calibrated = horizon_calibration(
            hazards=calibrated_hazards,
            **common_kwargs,
        )

        supported = (
            raw["supported"]
            and calibrated["supported"]
        )

        improvement = (

            raw["ece"] - calibrated["ece"]

            if supported

            else float("nan")
        )

        if supported:
            ece_improvements.append(
                improvement
            )

        results[str(step)] = {

            "raw": raw,

            "calibrated": calibrated,

            "ece_improvement": improvement,

            "supported": supported,
        }

    brier_comparison = compare_ipcw_models(

        model_hazards=calibrated_hazards,

        baseline_hazards=raw_hazards,

        durations=durations,

        events=events,

        censoring=censoring,

        weights=weights,

        evaluation_horizon=evaluation_horizon,

        min_survival=min_survival,

        min_effective_sample_size=(
            min_effective_sample_size
        ),
    )

    complete = (
        len(ece_improvements)
        == len(checkpoints)
    )

    return {

        "checkpoints": results,

        "mean_ece_improvement": (
            float(np.mean(ece_improvements))
            if complete
            else float("nan")
        ),

        "supported_checkpoints": len(
            ece_improvements
        ),

        "calibration_complete": complete,

        "ipcw_comparison": brier_comparison,

        "integrated_brier_skill": (
            brier_comparison[
                "integrated_brier_skill"
            ]
        ),
    }
