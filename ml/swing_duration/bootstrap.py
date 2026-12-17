
from __future__ import annotations

import numpy as np


DEFAULT_RESAMPLES = 2000
DEFAULT_CONFIDENCE = 0.95
DEFAULT_RANDOM_STATE = 42
DEFAULT_MIN_BLOCKS = 20
DEFAULT_MIN_VALID_FRACTION = 0.95


# =====================================================
# VALIDATION
# =====================================================

def validate_integer(value, name, minimum=1):

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"Invalid {name}")

    return int(value)


def validate_confidence(confidence):

    confidence = float(confidence)

    if (
        not np.isfinite(confidence)
        or not 0 < confidence < 1
    ):
        raise ValueError("Invalid confidence")

    return confidence


def validate_vector(values, name="values"):

    values = np.asarray(values, dtype=float)

    if (
        values.ndim != 1
        or len(values) == 0
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Invalid {name}")

    return values


def validate_weights(weights, n):

    if weights is None:
        return np.ones(n, dtype=float)

    weights = np.asarray(weights, dtype=float)

    if (
        weights.shape != (n,)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):
        raise ValueError("Invalid weights")

    return weights


def validate_bar_indices(bar_indices, n):

    indices = validate_vector(
        bar_indices,
        "bar indices",
    )

    if (
        len(indices) != n
        or (indices != np.floor(indices)).any()
        or (indices < 0).any()
        or (np.diff(indices) != 1).any()
    ):
        raise ValueError(
            "Bar indices must be consecutive "
            "and chronologically ordered"
        )

    return indices.astype(np.int64)


# =====================================================
# BLOCK LENGTH
# =====================================================

def recommended_block_length(
    horizon,
    multiplier=2.0,
):

    horizon = validate_integer(
        horizon,
        "horizon",
    )

    if (
        not np.isfinite(multiplier)
        or multiplier <= 0
    ):
        raise ValueError("Invalid multiplier")

    return max(
        1,
        int(np.ceil(horizon * multiplier)),
    )


def validate_block_support(
    n,
    block_length,
    min_blocks=DEFAULT_MIN_BLOCKS,
):

    n = validate_integer(n, "sample size")

    block_length = validate_integer(
        block_length,
        "block length",
    )

    min_blocks = validate_integer(
        min_blocks,
        "minimum blocks",
    )

    if block_length > n:
        raise ValueError(
            "Block length exceeds sample size"
        )

    available_blocks = n // block_length

    if available_blocks < min_blocks:
        raise ValueError(
            "Insufficient block support: "
            f"{available_blocks} available, "
            f"{min_blocks} required"
        )

    return available_blocks


# =====================================================
# MOVING BLOCK SAMPLING
# =====================================================

def moving_block_indices(
    n,
    block_length,
    rng,
):

    n = validate_integer(n, "sample size")

    block_length = validate_integer(
        block_length,
        "block length",
    )

    if block_length > n:
        raise ValueError(
            "Block length exceeds sample size"
        )

    number_of_blocks = int(
        np.ceil(n / block_length)
    )

    starts = rng.integers(
        low=0,
        high=n - block_length + 1,
        size=number_of_blocks,
    )

    offsets = np.arange(block_length)

    indices = (
        starts[:, None]
        + offsets[None, :]
    ).reshape(-1)

    return indices[:n]


# =====================================================
# CONFIDENCE INTERVAL
# =====================================================

def summarize_bootstrap(
    point_estimate,
    samples,
    confidence=DEFAULT_CONFIDENCE,
    min_valid_fraction=DEFAULT_MIN_VALID_FRACTION,
):

    confidence = validate_confidence(
        confidence
    )

    if (
        not np.isfinite(min_valid_fraction)
        or not 0 < min_valid_fraction <= 1
    ):
        raise ValueError(
            "Invalid minimum valid fraction"
        )

    samples = np.asarray(
        samples,
        dtype=float,
    )

    if samples.ndim != 1 or len(samples) == 0:
        raise ValueError(
            "Invalid bootstrap samples"
        )

    valid = samples[np.isfinite(samples)]

    valid_fraction = len(valid) / len(samples)

    if (
        not np.isfinite(point_estimate)
        or len(valid) < 2
        or valid_fraction < min_valid_fraction
    ):

        return {
            "point_estimate": float(point_estimate),
            "lower": float("nan"),
            "upper": float("nan"),
            "standard_error": float("nan"),
            "confidence": confidence,
            "resamples": len(samples),
            "valid_resamples": len(valid),
            "valid_fraction": valid_fraction,
            "supported": False,
            "positive_lower_bound": False,
        }

    alpha = 1.0 - confidence

    lower, upper = np.quantile(
        valid,
        [alpha / 2, 1 - alpha / 2],
    )

    return {

        "point_estimate": float(point_estimate),

        "bootstrap_mean": float(valid.mean()),

        "bootstrap_bias": float(
            valid.mean() - point_estimate
        ),

        "lower": float(lower),

        "upper": float(upper),

        "standard_error": float(
            valid.std(ddof=1)
        ),

        "confidence": confidence,

        "resamples": len(samples),

        "valid_resamples": len(valid),

        "valid_fraction": valid_fraction,

        "supported": True,

        "positive_lower_bound": bool(lower > 0),

        "positive_resample_fraction": float(
            (valid > 0).mean()
        ),
    }


# =====================================================
# GENERIC BLOCK BOOTSTRAP
# =====================================================

def block_bootstrap(
    statistic,
    n,
    block_length,
    bar_indices,
    n_resamples=DEFAULT_RESAMPLES,
    confidence=DEFAULT_CONFIDENCE,
    random_state=DEFAULT_RANDOM_STATE,
    min_blocks=DEFAULT_MIN_BLOCKS,
):

    n_resamples = validate_integer(
        n_resamples,
        "resamples",
        minimum=2,
    )

    confidence = validate_confidence(
        confidence
    )

    available_blocks = validate_block_support(
        n,
        block_length,
        min_blocks,
    )

    validate_bar_indices(bar_indices, n)

    rng = np.random.default_rng(random_state)

    original_indices = np.arange(n)

    point_estimate = float(
        statistic(original_indices)
    )

    samples = np.empty(
        n_resamples,
        dtype=float,
    )

    for i in range(n_resamples):

        indices = moving_block_indices(
            n=n,
            block_length=block_length,
            rng=rng,
        )

        samples[i] = statistic(indices)

    report = summarize_bootstrap(
        point_estimate=point_estimate,
        samples=samples,
        confidence=confidence,
    )

    report.update({

        "method": "moving_block_percentile",

        "observations": n,

        "block_length": block_length,

        "available_nonoverlapping_blocks": (
            available_blocks
        ),

        "random_state": random_state,
    })

    return report


# =====================================================
# WEIGHTED MEAN
# =====================================================

def bootstrap_mean(
    values,
    block_length,
    bar_indices,
    weights=None,
    **kwargs,
):

    values = validate_vector(values)

    weights = validate_weights(
        weights,
        len(values),
    )

    def statistic(indices):

        w = weights[indices]

        denominator = w.sum()

        if denominator <= 0:
            return float("nan")

        return float(
            np.dot(values[indices], w)
            / denominator
        )

    return block_bootstrap(

        statistic=statistic,

        n=len(values),

        block_length=block_length,

        bar_indices=bar_indices,

        **kwargs,
    )


# =====================================================
# PAIRED MODEL COMPARISON
# =====================================================

def bootstrap_loss_comparison(
    model_losses,
    baseline_losses,
    block_length,
    bar_indices,
    weights=None,
    metric="skill",
    **kwargs,
):

    model_losses = validate_vector(
        model_losses,
        "model losses",
    )

    baseline_losses = validate_vector(
        baseline_losses,
        "baseline losses",
    )

    if model_losses.shape != baseline_losses.shape:
        raise ValueError("Loss shape mismatch")

    if (
        (model_losses < 0).any()
        or (baseline_losses < 0).any()
    ):
        raise ValueError("Negative losses")

    if metric not in ("skill", "improvement"):
        raise ValueError("Invalid comparison metric")

    weights = validate_weights(
        weights,
        len(model_losses),
    )

    def statistic(indices):

        w = weights[indices]

        denominator = w.sum()

        if denominator <= 0:
            return float("nan")

        model_loss = np.dot(
            model_losses[indices],
            w,
        ) / denominator

        baseline_loss = np.dot(
            baseline_losses[indices],
            w,
        ) / denominator

        if metric == "improvement":

            return float(
                baseline_loss - model_loss
            )

        if baseline_loss <= 0:
            return float("nan")

        return float(
            1.0 - model_loss / baseline_loss
        )

    report = block_bootstrap(

        statistic=statistic,

        n=len(model_losses),

        block_length=block_length,

        bar_indices=bar_indices,

        **kwargs,
    )

    report["metric"] = metric

    report["model_loss"] = float(
        np.average(model_losses, weights=weights)
    )

    report["baseline_loss"] = float(
        np.average(baseline_losses, weights=weights)
    )

    return report


# =====================================================
# PER-OBSERVATION QUANTILE LOSSES
# =====================================================

def quantile_loss_rows(
    predictions,
    targets,
    quantiles=(0.10, 0.25, 0.50, 0.75, 0.90),
):

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    targets = validate_vector(
        targets,
        "targets",
    )

    quantiles = validate_vector(
        quantiles,
        "quantiles",
    )

    if (
        (quantiles <= 0).any()
        or (quantiles >= 1).any()
        or (np.diff(quantiles) <= 0).any()
    ):
        raise ValueError("Invalid quantiles")

    if (
        predictions.shape != (
            len(targets),
            len(quantiles),
        )
        or not np.isfinite(predictions).all()
    ):
        raise ValueError(
            "Invalid quantile predictions"
        )

    errors = (
        targets[:, None] - predictions
    )

    losses = np.maximum(
        quantiles[None, :] * errors,
        (quantiles[None, :] - 1.0) * errors,
    )

    return losses.mean(axis=1)


def absolute_error_rows(
    predictions,
    targets,
):

    predictions = validate_vector(
        predictions,
        "predictions",
    )

    targets = validate_vector(
        targets,
        "targets",
    )

    if predictions.shape != targets.shape:
        raise ValueError("Shape mismatch")

    return np.abs(targets - predictions)


# =====================================================
# INTERVAL COVERAGE AND SCORE
# =====================================================

def interval_loss_rows(
    targets,
    lower,
    upper,
    nominal_coverage=0.80,
):

    nominal_coverage = validate_confidence(
        nominal_coverage
    )

    targets = validate_vector(targets, "targets")
    lower = validate_vector(lower, "lower")
    upper = validate_vector(upper, "upper")

    if (
        targets.shape != lower.shape
        or targets.shape != upper.shape
        or (lower > upper).any()
    ):
        raise ValueError("Invalid intervals")

    covered = (
        (targets >= lower)
        & (targets <= upper)
    ).astype(float)

    width = upper - lower

    alpha = 1.0 - nominal_coverage

    interval_score = (

        width

        + (2.0 / alpha)
        * np.maximum(lower - targets, 0)

        + (2.0 / alpha)
        * np.maximum(targets - upper, 0)
    )

    return {

        "coverage": covered,

        "width": width,

        "interval_score": interval_score,
    }


def bootstrap_interval_coverage(
    targets,
    lower,
    upper,
    block_length,
    bar_indices,
    nominal_coverage=0.80,
    weights=None,
    **kwargs,
):

    rows = interval_loss_rows(

        targets=targets,

        lower=lower,

        upper=upper,

        nominal_coverage=nominal_coverage,
    )

    report = bootstrap_mean(

        values=rows["coverage"],

        block_length=block_length,

        bar_indices=bar_indices,

        weights=weights,

        **kwargs,
    )

    report["nominal_coverage"] = (
        nominal_coverage
    )

    report["coverage_gap"] = (

        report["point_estimate"]

        - nominal_coverage
    )

    return report


# =====================================================
# IPCW BRIER LOSS CONTRIBUTIONS
# =====================================================

def ipcw_brier_loss_rows(
    probabilities,
    outcomes,
    censor_weights,
):

    probabilities = validate_vector(
        probabilities,
        "probabilities",
    )

    outcomes = validate_vector(
        outcomes,
        "outcomes",
    )

    censor_weights = np.asarray(
        censor_weights,
        dtype=float,
    )

    if (
        probabilities.shape != outcomes.shape
        or probabilities.shape != censor_weights.shape
        or not np.isfinite(censor_weights).all()
        or (censor_weights < 0).any()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.isin(outcomes, [0, 1]).all()
    ):
        raise ValueError("Invalid IPCW inputs")

    return (

        censor_weights

        * (probabilities - outcomes) ** 2
    )


def integrated_brier_loss_rows(
    brier_loss_matrix,
):

    matrix = np.asarray(
        brier_loss_matrix,
        dtype=float,
    )

    if (
        matrix.ndim != 2
        or matrix.size == 0
        or not np.isfinite(matrix).all()
        or (matrix < 0).any()
    ):
        raise ValueError(
            "Invalid Brier loss matrix"
        )

    # Equal weighting of supported forecast steps.

    return matrix.mean(axis=1)


# =====================================================
# RESTORE THE ORIGINAL CANDLE TIMELINE
# =====================================================

def restore_timeline(
    values,
    eligible_bar_indices,
    timeline_bar_indices,
    weights=None,
):

    values = validate_vector(values)

    eligible = validate_vector(
        eligible_bar_indices,
        "eligible bar indices",
    )

    timeline = validate_bar_indices(
        timeline_bar_indices,
        len(timeline_bar_indices),
    )

    if (
        len(values) != len(eligible)
        or (eligible != np.floor(eligible)).any()
        or (np.diff(eligible) <= 0).any()
        or (eligible < timeline[0]).any()
        or (eligible > timeline[-1]).any()
    ):
        raise ValueError(
            "Invalid eligible bar indices"
        )

    weights = validate_weights(
        weights,
        len(values),
    )

    positions = (
        eligible.astype(np.int64)
        - timeline[0]
    )

    full_values = np.zeros(
        len(timeline),
        dtype=float,
    )

    full_weights = np.zeros(
        len(timeline),
        dtype=float,
    )

    full_values[positions] = values

    full_weights[positions] = weights

    return full_values, full_weights


# =====================================================
# BLOCK LENGTH SENSITIVITY
# =====================================================

def block_length_sensitivity(
    model_losses,
    baseline_losses,
    horizon,
    bar_indices,
    weights=None,
    multipliers=(1.0, 2.0, 4.0),
    **kwargs,
):

    model_losses = validate_vector(
        model_losses,
        "model losses",
    )

    baseline_losses = validate_vector(
        baseline_losses,
        "baseline losses",
    )

    if model_losses.shape != baseline_losses.shape:
        raise ValueError("Loss shape mismatch")

    validate_bar_indices(
        bar_indices,
        len(model_losses),
    )

    min_blocks = kwargs.get(
        "min_blocks",
        DEFAULT_MIN_BLOCKS,
    )

    results = {}

    for multiplier in multipliers:

        block_length = recommended_block_length(
            horizon,
            multiplier,
        )

        key = str(block_length)

        if key in results:
            continue

        try:

            validate_block_support(

                len(model_losses),

                block_length,

                min_blocks,
            )

        except ValueError as exc:

            results[key] = {

                "block_length": block_length,

                "supported": False,

                "positive_lower_bound": False,

                "reason": str(exc),
            }

            continue

        results[key] = bootstrap_loss_comparison(

            model_losses=model_losses,

            baseline_losses=baseline_losses,

            block_length=block_length,

            bar_indices=bar_indices,

            weights=weights,

            **kwargs,
        )

    complete = bool(results) and all(

        report["supported"]

        for report in results.values()
    )

    robust_positive = complete and all(

        report["positive_lower_bound"]

        for report in results.values()
    )

    return {

        "horizon": horizon,

        "results": results,

        "sensitivity_complete": complete,

        "robust_positive_skill": robust_positive,
    }
