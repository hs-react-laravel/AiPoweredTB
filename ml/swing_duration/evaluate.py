
from __future__ import annotations

import numpy as np

from ml.swing_duration.survival import (
    validate_hazards,
    validate_observations,
    hazards_to_survival,
    hazards_to_event_probability,
    conditional_duration_quantile,
)


EPSILON = 1e-12

DEFAULT_QUANTILES = (
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
)


# =====================================================
# VALIDATION
# =====================================================

def validate_evaluation_inputs(
    hazards,
    durations,
    events,
):

    hazards = validate_hazards(hazards)

    if hazards.ndim != 2:
        raise ValueError(
            "Hazards must be a two-dimensional matrix"
        )

    horizon = hazards.shape[1]

    durations, events = validate_observations(
        durations,
        events,
        horizon,
    )

    if len(hazards) != len(durations):
        raise ValueError(
            "Prediction and observation length mismatch"
        )

    return hazards, durations, events


def validate_weights(weights, n):

    if weights is None:

        return np.ones(
            n,
            dtype=float,
        )

    weights = np.asarray(
        weights,
        dtype=float,
    )

    if (
        weights.shape != (n,)
        or not np.isfinite(weights).all()
        or (weights <= 0).any()
    ):
        raise ValueError(
            "Invalid evaluation weights"
        )

    return weights


# =====================================================
# BASELINE SKILL SCORE
# =====================================================

def skill_score(
    model_loss,
    baseline_loss,
):

    model_loss = float(model_loss)

    baseline_loss = float(baseline_loss)

    if (
        not np.isfinite(model_loss)
        or not np.isfinite(baseline_loss)
        or model_loss < 0
        or baseline_loss <= 0
    ):
        return float("nan")

    return float(
        1.0 - model_loss / baseline_loss
    )


# =====================================================
# KAPLAN-MEIER CURVE TO HAZARDS
# =====================================================

def survival_curve_to_hazards(
    survival,
):
    """
    Convert S(1), ..., S(H) to discrete hazards.

    S(0) = 1 is implicit.

    Unsupported NaN tails must not be silently
    extrapolated.
    """

    survival = np.asarray(
        survival,
        dtype=float,
    )

    if (
        survival.ndim != 1
        or len(survival) == 0
        or not np.isfinite(survival).all()
        or (survival < 0).any()
        or (survival > 1).any()
    ):
        raise ValueError(
            "Invalid survival curve"
        )

    if (np.diff(survival) > 1e-12).any():

        raise ValueError(
            "Survival curve must be non-increasing"
        )

    previous = np.concatenate(
        [
            [1.0],
            survival[:-1],
        ]
    )

    ratio = np.divide(
        survival,
        previous,
        out=np.ones_like(survival),
        where=previous > 0,
    )

    return np.clip(
        1.0 - ratio,
        0.0,
        1.0,
    )


def broadcast_baseline_hazards(
    survival,
    n_observations,
):

    hazards = survival_curve_to_hazards(
        survival
    )

    if n_observations < 1:

        raise ValueError(
            "Invalid observation count"
        )

    return np.broadcast_to(
        hazards,
        (
            n_observations,
            len(hazards),
        ),
    )


# =====================================================
# SURVIVAL NEGATIVE LOG LIKELIHOOD
# =====================================================

def survival_negative_log_likelihood(
    hazards,
    durations,
    events,
    weights=None,
):
    """
    Observed event at d:

        -log(S(d-1) * h(d))

    Censored at d:

        -log(S(d))

    Average loss per original observation.
    """

    hazards, durations, events = (
        validate_evaluation_inputs(
            hazards,
            durations,
            events,
        )
    )

    weights = validate_weights(
        weights,
        len(durations),
    )

    probabilities = np.clip(
        hazards,
        EPSILON,
        1.0 - EPSILON,
    )

    log_survival = np.cumsum(
        np.log1p(-probabilities),
        axis=1,
    )

    log_survival = np.column_stack(
        [
            np.zeros(len(durations)),
            log_survival,
        ]
    )

    rows = np.arange(
        len(durations)
    )

    log_likelihood = log_survival[
        rows,
        durations,
    ].copy()

    observed = events == 1

    event_rows = rows[observed]

    event_steps = durations[observed]

    log_likelihood[observed] = (

        log_survival[
            event_rows,
            event_steps - 1,
        ]

        + np.log(
            probabilities[
                event_rows,
                event_steps - 1,
            ]
        )
    )

    return float(
        np.average(
            -log_likelihood,
            weights=weights,
        )
    )


# =====================================================
# HAZARD-LEVEL LOG LOSS
# =====================================================

def hazard_log_loss(
    hazards,
    durations,
    events,
    weights=None,
):
    """
    Weighted binary log loss per observed
    person-period row.
    """

    hazards, durations, events = (
        validate_evaluation_inputs(
            hazards,
            durations,
            events,
        )
    )

    weights = validate_weights(
        weights,
        len(durations),
    )

    observation_loss = (
        survival_negative_log_likelihood(
            hazards,
            durations,
            events,
            weights=weights,
        )
    )

    weighted_followup = np.average(
        durations,
        weights=weights,
    )

    return float(
        observation_loss
        / weighted_followup
    )


# =====================================================
# KNOWN OUTCOMES AT A SPECIFIC HORIZON
# =====================================================

def known_outcomes_at_step(
    durations,
    events,
    step,
):
    """
    An outcome at step k is known when:

    1. Event occurred on or before k.
    2. Observation remained under follow-up
       through k.

    Censored observations before k are unknown.
    """

    durations = np.asarray(durations)

    events = np.asarray(events)

    if (
        durations.ndim != 1
        or events.ndim != 1
        or len(durations) != len(events)
        or not np.isfinite(durations).all()
        or (durations < 1).any()
        or (durations != np.floor(durations)).any()
        or not np.isin(events, [0, 1]).all()
    ):
        raise ValueError(
            "Invalid observations"
        )

    if (
        isinstance(step, (bool, np.bool_))
        or not isinstance(step, (int, np.integer))
        or step < 1
    ):
        raise ValueError(
            "Invalid evaluation step"
        )

    occurred = (
        (events == 1)
        & (durations <= step)
    )

    known = (
        occurred
        | (durations >= step)
    )

    outcomes = occurred.astype(float)

    return known, outcomes


# =====================================================
# OBSERVED-CASE HORIZON BRIER SCORE
# =====================================================

def horizon_brier_score(
    hazards,
    durations,
    events,
    step,
    weights=None,
):
    """
    Brier score over observations whose outcome
    is known at the requested horizon.

    This is an observed-case metric, not IPCW.
    """

    hazards, durations, events = (
        validate_evaluation_inputs(
            hazards,
            durations,
            events,
        )
    )

    if (
        isinstance(step, (bool, np.bool_))
        or not isinstance(step, (int, np.integer))
        or step < 1
        or step > hazards.shape[1]
    ):
        raise ValueError(
            "Invalid evaluation step"
        )

    weights = validate_weights(
        weights,
        len(durations),
    )

    probabilities = (
        hazards_to_event_probability(
            hazards
        )[:, step - 1]
    )

    known, outcomes = known_outcomes_at_step(
        durations,
        events,
        step,
    )

    if not known.any():

        return {
            "step": int(step),
            "brier": float("nan"),
            "known_count": 0,
            "unknown_count": len(durations),
            "known_fraction": 0.0,
        }

    errors = (
        probabilities[known]
        - outcomes[known]
    ) ** 2

    score = np.average(
        errors,
        weights=weights[known],
    )

    return {

        "step": int(step),

        "brier": float(score),

        "known_count": int(
            known.sum()
        ),

        "unknown_count": int(
            (~known).sum()
        ),

        "known_fraction": float(
            known.mean()
        ),
    }


# =====================================================
# OBSERVED-CASE BRIER CURVE
# =====================================================

def brier_curve(
    hazards,
    durations,
    events,
    weights=None,
):

    hazards, durations, events = (
        validate_evaluation_inputs(
            hazards,
            durations,
            events,
        )
    )

    weights = validate_weights(
        weights,
        len(durations),
    )

    probabilities = (
        hazards_to_event_probability(
            hazards
        )
    )

    horizon = hazards.shape[1]

    result = []

    for step in range(
        1,
        horizon + 1,
    ):

        known, outcomes = (
            known_outcomes_at_step(
                durations,
                events,
                step,
            )
        )

        if known.any():

            errors = (
                probabilities[
                    known,
                    step - 1,
                ]
                - outcomes[known]
            ) ** 2

            score = float(
                np.average(
                    errors,
                    weights=weights[known],
                )
            )

        else:

            score = float("nan")

        result.append({

            "step": step,

            "brier": score,

            "known_count": int(
                known.sum()
            ),

            "unknown_count": int(
                (~known).sum()
            ),

            "known_fraction": float(
                known.mean()
            ),
        })

    return result


# =====================================================
# MEAN OBSERVED-CASE BRIER SCORE
# =====================================================

def mean_observed_brier(
    hazards,
    durations,
    events,
    weights=None,
    min_known_fraction=0.80,
):
    """
    Average discrete-time Brier score over
    sufficiently observed time steps.

    This is NOT censoring-adjusted integrated
    Brier score.
    """

    if not 0 < min_known_fraction <= 1:

        raise ValueError(
            "Invalid minimum known fraction"
        )

    curve = brier_curve(
        hazards,
        durations,
        events,
        weights=weights,
    )

    valid = [

        row["brier"]

        for row in curve

        if (
            np.isfinite(row["brier"])
            and row["known_fraction"]
            >= min_known_fraction
        )
    ]

    return {

        "mean_brier": (
            float(np.mean(valid))
            if valid
            else float("nan")
        ),

        "evaluated_steps": len(valid),

        "total_steps": len(curve),

        "min_known_fraction": (
            min_known_fraction
        ),
    }


# =====================================================
# PINBALL LOSS
# =====================================================

def pinball_loss(
    actual,
    predicted,
    quantile,
    weights=None,
):

    if not 0 < quantile < 1:

        raise ValueError(
            "Invalid quantile"
        )

    actual = np.asarray(
        actual,
        dtype=float,
    )

    predicted = np.asarray(
        predicted,
        dtype=float,
    )

    if (
        actual.ndim != 1
        or actual.shape != predicted.shape
        or len(actual) == 0
        or not np.isfinite(actual).all()
        or not np.isfinite(predicted).all()
    ):
        raise ValueError(
            "Invalid quantile predictions"
        )

    weights = validate_weights(
        weights,
        len(actual),
    )

    residual = actual - predicted

    losses = np.maximum(
        quantile * residual,
        (quantile - 1.0) * residual,
    )

    return float(
        np.average(
            losses,
            weights=weights,
        )
    )


# =====================================================
# CONDITIONAL DURATION EVALUATION
# =====================================================

def evaluate_conditional_duration(
    hazards,
    durations,
    events,
    weights=None,
):
    """
    Evaluate duration predictions on observed
    confirmation events only.

    Report prediction availability explicitly.
    Early censoring can bias these metrics.
    """

    hazards, durations, events = (
        validate_evaluation_inputs(
            hazards,
            durations,
            events,
        )
    )

    weights = validate_weights(
        weights,
        len(durations),
    )

    observed = events == 1

    observed_count = int(
        observed.sum()
    )

    if observed_count == 0:

        return {
            "observed_events": 0,
            "valid_predictions": 0,
            "prediction_coverage": 0.0,
            "median_mae": float("nan"),
            "median_rmse": float("nan"),
            "median_bias": float("nan"),
            "interval_coverage_80": float("nan"),
            "interval_width_80": float("nan"),
            "pinball": {},
        }

    predictions = np.column_stack([

        conditional_duration_quantile(
            hazards,
            quantile=q,
        )

        for q in DEFAULT_QUANTILES
    ])

    valid = (
        observed
        & np.isfinite(predictions).all(axis=1)
    )

    valid_count = int(
        valid.sum()
    )

    result = {

        "observed_events": observed_count,

        "valid_predictions": valid_count,

        "prediction_coverage": (
            valid_count / observed_count
        ),
    }

    if not valid.any():

        result.update({

            "median_mae": float("nan"),

            "median_rmse": float("nan"),

            "median_bias": float("nan"),

            "interval_coverage_80": float("nan"),

            "interval_width_80": float("nan"),

            "pinball": {},
        })

        return result

    actual = durations[valid]

    predicted = predictions[valid]

    w = weights[valid]

    median = predicted[:, 2]

    residual = median - actual

    lower = predicted[:, 0]

    upper = predicted[:, -1]

    covered = (
        (actual >= lower)
        & (actual <= upper)
    )

    result.update({

        "median_mae": float(
            np.average(
                np.abs(residual),
                weights=w,
            )
        ),

        "median_rmse": float(
            np.sqrt(
                np.average(
                    residual ** 2,
                    weights=w,
                )
            )
        ),

        "median_bias": float(
            np.average(
                residual,
                weights=w,
            )
        ),

        "interval_coverage_80": float(
            np.average(
                covered,
                weights=w,
            )
        ),

        "interval_width_80": float(
            np.average(
                upper - lower,
                weights=w,
            )
        ),

        "pinball": {

            f"q{round(q * 100):02d}":

                pinball_loss(
                    actual,
                    predicted[:, i],
                    q,
                    weights=w,
                )

            for i, q in enumerate(
                DEFAULT_QUANTILES
            )
        },
    })

    return result


# =====================================================
# COMPLETE SURVIVAL EVALUATION
# =====================================================

def evaluate_survival(
    hazards,
    durations,
    events,
    weights=None,
    checkpoints=None,
    min_known_fraction=0.80,
):

    hazards, durations, events = (
        validate_evaluation_inputs(
            hazards,
            durations,
            events,
        )
    )

    weights = validate_weights(
        weights,
        len(durations),
    )

    horizon = hazards.shape[1]

    if checkpoints is None:

        checkpoints = sorted(set([

            1,

            max(1, horizon // 4),

            max(1, horizon // 2),

            max(1, 3 * horizon // 4),

            horizon,
        ]))

    else:

        checkpoints = list(checkpoints)

        for step in checkpoints:

            if (
                isinstance(step, (bool, np.bool_))
                or not isinstance(
                    step,
                    (int, np.integer),
                )
                or step < 1
                or step > horizon
            ):
                raise ValueError(
                    "Invalid checkpoint"
                )

        checkpoints = sorted(
            set(checkpoints)
        )

    probabilities = (
        hazards_to_event_probability(
            hazards
        )
    )

    return {

        "horizon": horizon,

        "observations": len(durations),

        "observed_events": int(
            events.sum()
        ),

        "censored_observations": int(
            (events == 0).sum()
        ),

        "early_censored_observations": int(
            (
                (events == 0)
                & (durations < horizon)
            ).sum()
        ),

        "mean_event_probability": float(
            np.average(
                probabilities[:, -1],
                weights=weights,
            )
        ),

        "survival_nll": (
            survival_negative_log_likelihood(
                hazards,
                durations,
                events,
                weights=weights,
            )
        ),

        "hazard_logloss": hazard_log_loss(
            hazards,
            durations,
            events,
            weights=weights,
        ),

        "mean_observed_brier": (
            mean_observed_brier(
                hazards,
                durations,
                events,
                weights=weights,
                min_known_fraction=(
                    min_known_fraction
                ),
            )
        ),

        "checkpoints": {

            str(step): horizon_brier_score(
                hazards,
                durations,
                events,
                step,
                weights=weights,
            )

            for step in checkpoints
        },

        "conditional_duration": (
            evaluate_conditional_duration(
                hazards,
                durations,
                events,
                weights=weights,
            )
        ),
    }


# =====================================================
# MODEL VS BASELINE COMPARISON
# =====================================================

def compare_survival_models(
    model_hazards,
    baseline_hazards,
    durations,
    events,
    weights=None,
    checkpoints=None,
    min_known_fraction=0.80,
):

    model_hazards = validate_hazards(
        model_hazards
    )

    baseline_hazards = validate_hazards(
        baseline_hazards
    )

    if (
        model_hazards.ndim != 2
        or baseline_hazards.shape
        != model_hazards.shape
    ):
        raise ValueError(
            "Model and baseline shape mismatch"
        )

    if checkpoints is not None:
        checkpoints = tuple(checkpoints)

    model = evaluate_survival(
        model_hazards,
        durations,
        events,
        weights=weights,
        checkpoints=checkpoints,
        min_known_fraction=min_known_fraction,
    )

    baseline = evaluate_survival(
        baseline_hazards,
        durations,
        events,
        weights=weights,
        checkpoints=checkpoints,
        min_known_fraction=min_known_fraction,
    )

    skill = {

        "survival_nll_skill": skill_score(
            model["survival_nll"],
            baseline["survival_nll"],
        ),

        "hazard_logloss_skill": skill_score(
            model["hazard_logloss"],
            baseline["hazard_logloss"],
        ),

        "mean_brier_skill": skill_score(

            model[
                "mean_observed_brier"
            ]["mean_brier"],

            baseline[
                "mean_observed_brier"
            ]["mean_brier"],
        ),
    }

    checkpoint_skill = {}

    for key in model["checkpoints"]:

        checkpoint_skill[key] = skill_score(

            model[
                "checkpoints"
            ][key]["brier"],

            baseline[
                "checkpoints"
            ][key]["brier"],
        )

    # Compare duration predictions only on
    # the same observed-event population.

    model_valid = (
        hazards_to_event_probability(
            model_hazards
        )[:, -1] > 0
    )

    baseline_valid = (
        hazards_to_event_probability(
            baseline_hazards
        )[:, -1] > 0
    )

    common = (
        (np.asarray(events) == 1)
        & model_valid
        & baseline_valid
    )

    if common.any():

        actual = np.asarray(
            durations
        )[common]

        w = validate_weights(
            weights,
            len(durations),
        )[common]

        model_median = (
            conditional_duration_quantile(
                model_hazards[common],
                quantile=0.5,
            )
        )

        baseline_median = (
            conditional_duration_quantile(
                baseline_hazards[common],
                quantile=0.5,
            )
        )

        model_mae = float(
            np.average(
                np.abs(
                    model_median - actual
                ),
                weights=w,
            )
        )

        baseline_mae = float(
            np.average(
                np.abs(
                    baseline_median - actual
                ),
                weights=w,
            )
        )

    else:

        model_mae = float("nan")

        baseline_mae = float("nan")

    skill["median_mae_skill"] = skill_score(
        model_mae,
        baseline_mae,
    )

    return {

        "model": model,

        "baseline": baseline,

        "skill": skill,

        "checkpoint_brier_skill": (
            checkpoint_skill
        ),

        "common_duration_population": {

            "observations": int(
                common.sum()
            ),

            "model_mae": model_mae,

            "baseline_mae": baseline_mae,
        },
    }
