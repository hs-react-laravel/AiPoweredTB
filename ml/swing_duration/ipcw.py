
from __future__ import annotations

import numpy as np

from ml.swing_duration.evaluate import (
    skill_score,
    validate_weights,
    validate_evaluation_inputs,
)

from ml.swing_duration.survival import (
    validate_observations,
    hazards_to_event_probability,
)


DEFAULT_MIN_CENSORING_SURVIVAL = 0.10


# =====================================================
# CENSORING DISTRIBUTION
# =====================================================

class CensoringDistribution:
    """
    Estimate the probability of remaining observable
    through each discrete candle step.

    Censoring occurs after the final observed candle.

    G(k) = P(C >= k)

    An observation censored at k is still observable
    at k, but not at k+1.
    """

    def __init__(self, horizon):

        if (
            isinstance(horizon, (bool, np.bool_))
            or not isinstance(horizon, (int, np.integer))
            or horizon < 1
        ):
            raise ValueError("Invalid horizon")

        self.horizon = int(horizon)

        self.survival_ = None
        self.at_risk_ = None
        self.censored_ = None
        self.events_ = None

    def fit(
        self,
        durations,
        events,
        weights=None,
    ):

        durations, events = validate_observations(
            durations,
            events,
            self.horizon,
        )

        n = len(durations)

        if n == 0:
            raise ValueError("Empty censoring dataset")

        weights = validate_weights(weights, n)

        H = self.horizon

        survival = np.full(
            H + 1,
            np.nan,
            dtype=float,
        )

        at_risk = np.zeros(H + 1)
        censored = np.zeros(H + 1)
        event_counts = np.zeros(H + 1)

        survival[0] = 1.0

        # All valid observations have at least
        # one observable future candle.

        survival[1] = 1.0

        for k in range(1, H + 1):

            risk_mask = durations >= k

            censor_mask = (
                (durations == k)
                & (events == 0)
            )

            event_mask = (
                (durations == k)
                & (events == 1)
            )

            risk = weights[risk_mask].sum()

            censor_count = (
                weights[censor_mask].sum()
            )

            event_count = (
                weights[event_mask].sum()
            )

            at_risk[k] = risk
            censored[k] = censor_count
            event_counts[k] = event_count

            if k == H:
                break

            # Confirmation is observed during candle k.
            # Censoring occurs after candle k.
            #
            # Remove confirmed events before
            # estimating the end-of-candle
            # censoring hazard.

            censor_risk = risk - event_count

            if survival[k] == 0:

                survival[k + 1] = 0.0

            elif (
                censor_risk <= 0
                or not np.isfinite(survival[k])
            ):

                # No information about later
                # censoring probabilities.

                survival[k + 1] = np.nan

            else:

                censor_hazard = np.clip(
                    censor_count / censor_risk,
                    0.0,
                    1.0,
                )

                survival[k + 1] = (
                    survival[k]
                    * (1.0 - censor_hazard)
                )

        self.survival_ = survival
        self.at_risk_ = at_risk
        self.censored_ = censored
        self.events_ = event_counts

        return self

    def _require_fitted(self):

        if self.survival_ is None:

            raise RuntimeError(
                "Censoring distribution is not fitted"
            )

    def predict(self, steps):

        self._require_fitted()

        steps = np.asarray(
            steps,
            dtype=float,
        )

        if (
            not np.isfinite(steps).all()
            or (steps != np.floor(steps)).any()
            or (steps < 0).any()
            or (steps > self.horizon).any()
        ):

            raise ValueError(
                "Invalid censoring prediction steps"
            )

        return self.survival_[
            steps.astype(np.int64)
        ]

    def report(self):

        self._require_fitted()

        return {
            "horizon": self.horizon,

            "survival": self.survival_.tolist(),

            "at_risk": self.at_risk_.tolist(),

            "censored": self.censored_.tolist(),

            "events": self.events_.tolist(),
        }


# =====================================================
# EVALUATION SUPPORT
# =====================================================

def validate_min_survival(value):

    value = float(value)

    if (
        not np.isfinite(value)
        or not 0 < value <= 1
    ):

        raise ValueError(
            "Invalid minimum censoring survival"
        )

    return value


def validate_step(step, horizon):

    if (
        isinstance(step, (bool, np.bool_))
        or not isinstance(step, (int, np.integer))
        or step < 1
        or step > horizon
    ):

        raise ValueError(
            "Invalid evaluation step"
        )

    return int(step)


# =====================================================
# IPCW OUTCOMES AND WEIGHTS
# =====================================================

def ipcw_outcomes(
    durations,
    events,
    step,
    censoring,
    min_survival=DEFAULT_MIN_CENSORING_SURVIVAL,
):
    """
    Return:
        outcomes: binary event indicators
        weights: inverse censoring weights
        supported: whether evaluation is supported

    Unknown outcomes receive zero weight.

    Unsupported evaluation horizons are rejected.
    """

    censoring._require_fitted()

    step = validate_step(
        step,
        censoring.horizon,
    )

    min_survival = validate_min_survival(
        min_survival
    )

    durations, events = validate_observations(
        durations,
        events,
        censoring.horizon,
    )

    observed_event = (
        (events == 1)
        & (durations <= step)
    )

    observed_no_event = (
        ~observed_event
        & (durations >= step)
    )

    outcomes = observed_event.astype(float)

    weights = np.zeros(
        len(durations),
        dtype=float,
    )

    G_step = float(
        censoring.predict(step)
    )

    # Conservative support requirement:
    # require adequate G(k) for the entire
    # evaluation horizon.

    if (
        not np.isfinite(G_step)
        or G_step < min_survival
    ):

        return outcomes, weights, False

    if observed_event.any():

        G_event = censoring.predict(
            durations[observed_event]
        )

        if (
            not np.isfinite(G_event).all()
            or (G_event < min_survival).any()
        ):

            return outcomes, weights, False

        weights[observed_event] = (
            1.0 / G_event
        )

    weights[observed_no_event] = (
        1.0 / G_step
    )

    return outcomes, weights, True


# =====================================================
# INTERNAL BRIER CALCULATION
# =====================================================

def _score_probability_at_step(
    probabilities,
    durations,
    events,
    step,
    censoring,
    observation_weights,
    min_survival,
):

    outcomes, censor_weights, supported = (
        ipcw_outcomes(
            durations=durations,
            events=events,
            step=step,
            censoring=censoring,
            min_survival=min_survival,
        )
    )

    combined_weights = (
        observation_weights * censor_weights
    )

    known = censor_weights > 0

    total_weight = combined_weights.sum()

    squared_weight = np.sum(
        combined_weights ** 2
    )

    effective_sample_size = (
        total_weight ** 2 / squared_weight
        if squared_weight > 0
        else 0.0
    )

    if not supported or not known.any():

        score = float("nan")

    else:

        errors = (
            probabilities - outcomes
        ) ** 2

        # Standard IPCW normalization:
        # divide by original observation weight,
        # NOT by the sum of censoring weights.

        score = float(
            np.sum(
                combined_weights * errors
            )
            / observation_weights.sum()
        )

    return {

        "step": int(step),

        "brier": score,

        "supported": bool(
            supported and known.any()
        ),

        "observations": len(durations),

        "known_count": int(known.sum()),

        "unknown_count": int((~known).sum()),

        "censoring_survival": float(
            censoring.predict(step)
        ),

        "effective_sample_size": float(
            effective_sample_size
        ),

        "max_ipcw_weight": float(
            censor_weights.max()
        ) if len(censor_weights) else 0.0,
    }


# =====================================================
# IPCW HORIZON BRIER SCORE
# =====================================================

def ipcw_brier_score(
    hazards,
    durations,
    events,
    step,
    censoring,
    weights=None,
    min_survival=DEFAULT_MIN_CENSORING_SURVIVAL,
):

    hazards, durations, events = (
        validate_evaluation_inputs(
            hazards,
            durations,
            events,
        )
    )

    if len(durations) == 0:

        raise ValueError(
            "Empty evaluation dataset"
        )

    horizon = hazards.shape[1]

    if censoring.horizon != horizon:

        raise ValueError(
            "Censoring horizon mismatch"
        )

    step = validate_step(step, horizon)

    observation_weights = validate_weights(
        weights,
        len(durations),
    )

    probabilities = (
        hazards_to_event_probability(
            hazards
        )[:, step - 1]
    )

    return _score_probability_at_step(
        probabilities=probabilities,
        durations=durations,
        events=events,
        step=step,
        censoring=censoring,
        observation_weights=observation_weights,
        min_survival=min_survival,
    )


# =====================================================
# IPCW BRIER CURVE
# =====================================================

def ipcw_brier_curve(
    hazards,
    durations,
    events,
    censoring,
    weights=None,
    min_survival=DEFAULT_MIN_CENSORING_SURVIVAL,
):

    hazards, durations, events = (
        validate_evaluation_inputs(
            hazards,
            durations,
            events,
        )
    )

    if len(durations) == 0:

        raise ValueError(
            "Empty evaluation dataset"
        )

    horizon = hazards.shape[1]

    if censoring.horizon != horizon:

        raise ValueError(
            "Censoring horizon mismatch"
        )

    observation_weights = validate_weights(
        weights,
        len(durations),
    )

    # Calculate cumulative probabilities once.

    probabilities = (
        hazards_to_event_probability(
            hazards
        )
    )

    result = []

    for k in range(1, horizon + 1):

        row = _score_probability_at_step(
            probabilities=probabilities[:, k - 1],
            durations=durations,
            events=events,
            step=k,
            censoring=censoring,
            observation_weights=observation_weights,
            min_survival=min_survival,
        )

        result.append(row)

    return result


# =====================================================
# DISCRETE INTEGRATED BRIER SCORE
# =====================================================

def integrated_brier_from_curve(
    curve,
    evaluation_horizon=None,
    min_effective_sample_size=1,
):

    if not curve:

        raise ValueError("Empty Brier curve")

    if (
        not np.isfinite(min_effective_sample_size)
        or min_effective_sample_size < 1
    ):

        raise ValueError(
            "Invalid effective sample size"
        )

    if evaluation_horizon is None:

        evaluation_horizon = len(curve)

    evaluation_horizon = validate_step(
        evaluation_horizon,
        len(curve),
    )

    selected = curve[:evaluation_horizon]

    expected_steps = list(
        range(1, evaluation_horizon + 1)
    )

    actual_steps = [
        row["step"] for row in selected
    ]

    if actual_steps != expected_steps:

        raise ValueError(
            "Brier curve must contain consecutive steps"
        )

    valid = [

        row

        for row in selected

        if (
            row["supported"]
            and np.isfinite(row["brier"])
            and row["effective_sample_size"]
            >= min_effective_sample_size
        )
    ]

    complete = (
        len(valid) == evaluation_horizon
    )

    # Never silently shorten the requested
    # integration horizon.

    ibs = (
        float(
            np.mean([
                row["brier"]
                for row in selected
            ])
        )
        if complete
        else float("nan")
    )

    return {

        "integrated_brier": ibs,

        "evaluation_horizon": (
            evaluation_horizon
        ),

        "evaluated_steps": len(valid),

        "complete": complete,

        "unsupported_steps": [

            row["step"]

            for row in selected

            if (
                not row["supported"]
                or not np.isfinite(row["brier"])
                or row["effective_sample_size"]
                < min_effective_sample_size
            )
        ],
    }


def integrated_brier_score(
    hazards,
    durations,
    events,
    censoring,
    weights=None,
    evaluation_horizon=None,
    min_survival=DEFAULT_MIN_CENSORING_SURVIVAL,
    min_effective_sample_size=1,
):

    curve = ipcw_brier_curve(
        hazards=hazards,
        durations=durations,
        events=events,
        censoring=censoring,
        weights=weights,
        min_survival=min_survival,
    )

    result = integrated_brier_from_curve(
        curve,
        evaluation_horizon=evaluation_horizon,
        min_effective_sample_size=(
            min_effective_sample_size
        ),
    )

    result["curve"] = curve

    return result


# =====================================================
# MODEL VS BASELINE
# =====================================================

def compare_ipcw_models(
    model_hazards,
    baseline_hazards,
    durations,
    events,
    censoring,
    weights=None,
    evaluation_horizon=None,
    min_survival=DEFAULT_MIN_CENSORING_SURVIVAL,
    min_effective_sample_size=1,
):

    model_hazards = np.asarray(
        model_hazards,
        dtype=float,
    )

    baseline_hazards = np.asarray(
        baseline_hazards,
        dtype=float,
    )

    if (
        model_hazards.ndim != 2
        or model_hazards.shape
        != baseline_hazards.shape
    ):

        raise ValueError(
            "Model and baseline shape mismatch"
        )

    common_kwargs = {

        "durations": durations,

        "events": events,

        "censoring": censoring,

        "weights": weights,

        "evaluation_horizon": (
            evaluation_horizon
        ),

        "min_survival": min_survival,

        "min_effective_sample_size": (
            min_effective_sample_size
        ),
    }

    model = integrated_brier_score(
        hazards=model_hazards,
        **common_kwargs,
    )

    baseline = integrated_brier_score(
        hazards=baseline_hazards,
        **common_kwargs,
    )

    skill = skill_score(
        model["integrated_brier"],
        baseline["integrated_brier"],
    )

    step_skill = {}

    for m, b in zip(
        model["curve"],
        baseline["curve"],
    ):

        supported = (
            m["supported"]
            and b["supported"]
            and m["effective_sample_size"]
            >= min_effective_sample_size
            and b["effective_sample_size"]
            >= min_effective_sample_size
        )

        step_skill[str(m["step"])] = (

            skill_score(
                m["brier"],
                b["brier"],
            )

            if supported

            else float("nan")
        )

    return {

        "model": model,

        "baseline": baseline,

        "integrated_brier_skill": skill,

        "step_brier_skill": step_skill,

        "evaluation_complete": (
            model["complete"]
            and baseline["complete"]
        ),
    }
