
from __future__ import annotations

import json
import math

from dataclasses import dataclass, asdict
from pathlib import Path
from numbers import Real, Integral


MODEL_VERSION = "1.0.0"

SCALE_HORIZONS = {
    "micro": 9,
    "intermediate": 45,
    "major": 213,
}

VALID_TARGETS = (
    "pivot",
    "confirmation",
    "survival",
)

VALID_CANDIDATES = (
    "calibrated_ml",
    "raw_ml",
    "baseline",
)


# =====================================================
# ACCEPTANCE POLICY
# =====================================================

@dataclass(frozen=True)
class AcceptancePolicy:

    min_observations: int = 500
    min_unique_events: int = 100

    min_blocks: int = 20
    min_resamples: int = 2000

    min_valid_fraction: float = 0.95
    confidence: float = 0.95

    min_primary_skill: float = 0.02
    min_skill_lower_bound: float = 0.0

    min_median_mae_skill: float = 0.0

    max_quantile_calibration_error: float = 0.05

    min_coverage_50: float = 0.45
    min_coverage_80: float = 0.75

    max_width_ratio_80: float = 0.80

    max_ece: float = 0.05

    min_censoring_survival: float = 0.10

    min_calibration_skill: float = 0.0

    require_robust_sensitivity: bool = True

    block_multipliers: tuple = (1.0, 2.0, 4.0)

    def __post_init__(self):

        for name in (
            "min_observations",
            "min_unique_events",
            "min_blocks",
            "min_resamples",
        ):

            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < 1
            ):
                raise ValueError(
                    f"Invalid policy: {name}"
                )

        for name in (
            "min_valid_fraction",
            "confidence",
            "max_quantile_calibration_error",
            "min_coverage_50",
            "min_coverage_80",
            "max_width_ratio_80",
            "max_ece",
            "min_censoring_survival",
        ):

            value = getattr(self, name)

            if (
                not is_number(value)
                or not 0 < value <= 1
            ):
                raise ValueError(
                    f"Invalid policy: {name}"
                )

        if self.confidence >= 1:
            raise ValueError("Invalid confidence")

        for name in (
            "min_primary_skill",
            "min_skill_lower_bound",
            "min_median_mae_skill",
            "min_calibration_skill",
        ):

            if not is_number(
                getattr(self, name)
            ):
                raise ValueError(
                    f"Invalid policy: {name}"
                )

        if self.min_coverage_50 > self.min_coverage_80:
            raise ValueError(
                "Invalid coverage requirements"
            )

        if (
            not self.block_multipliers
            or any(
                not is_number(x) or x <= 0
                for x in self.block_multipliers
            )
        ):
            raise ValueError(
                "Invalid block multipliers"
            )

        if 2.0 not in self.block_multipliers:
            raise ValueError(
                "Primary block multiplier required"
            )


# =====================================================
# VALIDATION HELPERS
# =====================================================

def is_number(value):

    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def is_count(value):

    return (
        is_number(value)
        and value >= 0
        and float(value).is_integer()
    )


def get_value(report, path):

    current = report

    for key in path.split("."):

        if not isinstance(current, dict):
            return None

        if key not in current:
            return None

        current = current[key]

    return current


def validate_context(scale, target):

    if scale not in SCALE_HORIZONS:
        raise ValueError("Invalid scale")

    if target not in VALID_TARGETS:
        raise ValueError("Invalid target")

    return SCALE_HORIZONS[scale]


# =====================================================
# GATE RESULTS
# =====================================================

@dataclass(frozen=True)
class GateResult:

    name: str
    passed: bool
    actual: object
    requirement: str
    reason: str


class GateCollector:

    def __init__(self):

        self.results = []

    def add(
        self,
        name,
        passed,
        actual,
        requirement,
    ):

        passed = bool(passed)

        if isinstance(actual, Real):

            if not isinstance(actual, bool):

                actual = (
                    float(actual)
                    if math.isfinite(float(actual))
                    else None
                )

        self.results.append(

            GateResult(

                name=name,

                passed=passed,

                actual=actual,

                requirement=requirement,

                reason=(
                    "passed"
                    if passed
                    else "missing or failed requirement"
                ),
            )
        )

    def minimum(
        self,
        report,
        path,
        threshold,
        strict=False,
    ):

        value = get_value(report, path)

        passed = is_number(value) and (

            value > threshold

            if strict

            else value >= threshold
        )

        operator = ">" if strict else ">="

        self.add(
            path,
            passed,
            value,
            f"{operator} {threshold}",
        )

    def maximum(
        self,
        report,
        path,
        threshold,
    ):

        value = get_value(report, path)

        self.add(

            path,

            is_number(value)
            and 0 <= value <= threshold,

            value,

            f"between 0 and {threshold}",
        )

    def count_minimum(
        self,
        report,
        path,
        threshold,
    ):

        value = get_value(report, path)

        self.add(

            path,

            is_count(value)
            and value >= threshold,

            value,

            f"integer >= {threshold}",
        )

    def true(self, report, path):

        value = get_value(report, path)

        self.add(
            path,
            value is True,
            value,
            "True",
        )

    def zero(self, report, path):

        value = get_value(report, path)

        self.add(

            path,

            is_number(value)
            and value == 0,

            value,

            "0",
        )

    def probability_minimum(
        self,
        report,
        path,
        threshold,
    ):

        value = get_value(report, path)

        self.add(

            path,

            is_number(value)
            and threshold <= value <= 1,

            value,

            f"between {threshold} and 1",
        )

    @property
    def passed(self):

        return bool(self.results) and all(
            result.passed
            for result in self.results
        )

    def report(self):

        return {

            "accepted": self.passed,

            "total_gates": len(self.results),

            "passed_gates": sum(
                result.passed
                for result in self.results
            ),

            "failed_gates": [

                result.name

                for result in self.results

                if not result.passed
            ],

            "gates": [

                asdict(result)

                for result in self.results
            ],
        }


# =====================================================
# COMMON DATA INTEGRITY GATES
# =====================================================

def evaluate_common_gates(
    report,
    gates,
    policy,
):

    gates.count_minimum(

        report,

        "support.observations",

        policy.min_observations,
    )

    gates.count_minimum(

        report,

        "support.unique_events",

        policy.min_unique_events,
    )

    observations = get_value(
        report,
        "support.observations",
    )

    unique_events = get_value(
        report,
        "support.unique_events",
    )

    gates.add(

        "support.consistent_counts",

        is_count(observations)
        and is_count(unique_events)
        and unique_events <= observations,

        unique_events,

        "unique events <= observations",
    )

    for name in (

        "integrity.no_leakage",

        "integrity.temporal_split_valid",

        "integrity.common_evaluation_sample",

        "integrity.frozen_predictions",

        "integrity.selection_partition",
    ):

        gates.true(report, name)

    gates.zero(
        report,
        "integrity.invalid_predictions",
    )


# =====================================================
# BOOTSTRAP GATES
# =====================================================

def evaluate_bootstrap_gates(
    report,
    gates,
    policy,
    horizon,
    prefix="bootstrap",
    minimum_skill=None,
):

    if minimum_skill is None:

        minimum_skill = (
            policy.min_primary_skill
        )

    sensitivity = get_value(
        report,
        prefix,
    )

    if not isinstance(sensitivity, dict):

        gates.add(

            prefix,

            False,

            None,

            "bootstrap report required",
        )

        return

    multipliers = (

        policy.block_multipliers

        if policy.require_robust_sensitivity

        else (2.0,)
    )

    expected_lengths = sorted({

        math.ceil(horizon * multiplier)

        for multiplier in multipliers
    })

    for block_length in expected_lengths:

        path = (
            f"{prefix}.results.{block_length}"
        )

        gates.true(
            report,
            f"{path}.supported",
        )

        gates.count_minimum(

            report,

            f"{path}.available_nonoverlapping_blocks",

            policy.min_blocks,
        )

        gates.count_minimum(

            report,

            f"{path}.resamples",

            policy.min_resamples,
        )

        gates.probability_minimum(

            report,

            f"{path}.valid_fraction",

            policy.min_valid_fraction,
        )

        gates.minimum(

            report,

            f"{path}.point_estimate",

            minimum_skill,
        )

        gates.minimum(

            report,

            f"{path}.lower",

            policy.min_skill_lower_bound,

            strict=True,
        )

        actual_confidence = get_value(

            report,

            f"{path}.confidence",
        )

        gates.add(

            f"{path}.confidence",

            is_number(actual_confidence)
            and math.isclose(
                actual_confidence,
                policy.confidence,
                abs_tol=1e-9,
            ),

            actual_confidence,

            str(policy.confidence),
        )

        actual_length = get_value(

            report,

            f"{path}.block_length",
        )

        gates.add(

            f"{path}.block_length",

            is_count(actual_length)
            and actual_length == block_length,

            actual_length,

            str(block_length),
        )

        lower = get_value(
            report,
            f"{path}.lower",
        )

        upper = get_value(
            report,
            f"{path}.upper",
        )

        gates.add(

            f"{path}.interval_valid",

            is_number(lower)
            and is_number(upper)
            and lower <= upper
            and upper <= 1.0 + 1e-9,

            upper,

            "finite lower <= upper <= 1",
        )

        point = get_value(
            report,
            f"{path}.point_estimate",
        )

        gates.add(

            f"{path}.skill_valid",

            is_number(point)
            and point <= 1.0 + 1e-9,

            point,

            "skill <= 1",
        )

        metric = get_value(
            report,
            f"{path}.metric",
        )

        gates.add(

            f"{path}.metric",

            metric == "skill",

            metric,

            "skill",
        )

    # All block sizes must describe the same
    # original point estimate.

    points = [

        get_value(

            report,

            f"{prefix}.results."
            f"{length}.point_estimate",
        )

        for length in expected_lengths
    ]

    gates.add(

        f"{prefix}.consistent_point_estimate",

        all(is_number(x) for x in points)

        and all(

            math.isclose(
                x,
                points[0],
                abs_tol=1e-9,
            )

            for x in points
        ),

        points,

        "identical original skill",
    )


# =====================================================
# QUANTILE RELIABILITY GATES
# =====================================================

def evaluate_quantile_gates(
    report,
    gates,
    policy,
    horizon,
):

    gates.maximum(

        report,

        "metrics.mean_quantile_calibration_error",

        policy.max_quantile_calibration_error,
    )

    gates.probability_minimum(

        report,

        "metrics.coverage_50",

        policy.min_coverage_50,
    )

    gates.probability_minimum(

        report,

        "metrics.coverage_80",

        policy.min_coverage_80,
    )

    gates.maximum(

        report,

        "metrics.mean_width_80",

        horizon * policy.max_width_ratio_80,
    )

    gates.zero(

        report,

        "metrics.quantile_crossing_rate",
    )

    gates.zero(

        report,

        "metrics.interval_nesting_violations",
    )

    gates.true(

        report,

        "metrics.duration_bounds_valid",
    )

    gates.true(

        report,

        "metrics.conditional_target_valid",
    )


# =====================================================
# SURVIVAL RELIABILITY GATES
# =====================================================

def evaluate_survival_gates(
    report,
    gates,
    policy,
):

    gates.maximum(

        report,

        "metrics.ece",

        policy.max_ece,
    )

    gates.zero(

        report,

        "metrics.monotonicity_violations",
    )

    gates.zero(

        report,

        "metrics.probability_violations",
    )

    gates.probability_minimum(

        report,

        "metrics.min_censoring_survival",

        policy.min_censoring_survival,
    )

    gates.true(

        report,

        "metrics.required_horizons_supported",
    )


# =====================================================
# PRIMARY LOSS CONSISTENCY
# =====================================================

def evaluate_loss_consistency(
    report,
    gates,
    horizon,
    prefix="bootstrap",
    loss_path="metrics.primary_loss",
    reference_path="metrics.baseline_loss",
):

    model_loss = get_value(
        report,
        loss_path,
    )

    reference_loss = get_value(
        report,
        reference_path,
    )

    point = get_value(

        report,

        f"{prefix}.results."
        f"{2 * horizon}.point_estimate",
    )

    valid = (

        is_number(model_loss)

        and is_number(reference_loss)

        and model_loss >= 0

        and reference_loss > 0

        and is_number(point)
    )

    expected = (

        1.0 - model_loss / reference_loss

        if valid

        else None
    )

    gates.add(

        f"{prefix}.loss_consistency",

        valid and math.isclose(

            point,

            expected,

            rel_tol=1e-7,

            abs_tol=1e-9,
        ),

        point,

        f"skill calculated from losses: {expected}",
    )


# =====================================================
# CANDIDATE EVALUATION
# =====================================================

def evaluate_candidate(
    report,
    scale,
    target,
    candidate,
    policy=None,
):

    policy = policy or AcceptancePolicy()

    horizon = validate_context(
        scale,
        target,
    )

    if candidate not in VALID_CANDIDATES:
        raise ValueError("Invalid candidate")

    if not isinstance(report, dict):
        raise ValueError("Invalid evaluation report")

    gates = GateCollector()

    # Validate the identity of the report.

    for key, expected in (

        ("scale", scale),

        ("target", target),

        ("candidate", candidate),

        ("horizon", horizon),
    ):

        actual = report.get(key)

        gates.add(

            f"identity.{key}",

            actual == expected,

            actual,

            str(expected),
        )

    evaluation_id = report.get(
        "evaluation_id"
    )

    gates.add(

        "identity.evaluation_id",

        isinstance(evaluation_id, str)
        and bool(evaluation_id.strip()),

        evaluation_id,

        "nonempty evaluation ID",
    )

    expected_metric = (

        "integrated_brier"

        if target == "survival"

        else "mean_pinball"
    )

    gates.add(

        "identity.primary_metric",

        report.get("primary_metric")
        == expected_metric,

        report.get("primary_metric"),

        expected_metric,
    )

    evaluate_common_gates(
        report,
        gates,
        policy,
    )

    primary_loss = get_value(

        report,

        "metrics.primary_loss",
    )

    gates.add(

        "metrics.primary_loss",

        is_number(primary_loss)
        and primary_loss >= 0,

        primary_loss,

        "finite nonnegative loss",
    )

    if target == "survival":

        evaluate_survival_gates(
            report,
            gates,
            policy,
        )

    else:

        evaluate_quantile_gates(
            report,
            gates,
            policy,
            horizon,
        )

    # Baselines do not need to outperform
    # themselves.

    if candidate != "baseline":

        evaluate_bootstrap_gates(

            report,

            gates,

            policy,

            horizon,
        )

        evaluate_loss_consistency(

            report,

            gates,

            horizon,
        )

        if target != "survival":

            gates.minimum(

                report,

                "metrics.median_mae_skill",

                policy.min_median_mae_skill,
            )

    # Calibrated models must also outperform
    # their raw counterparts.

    if candidate == "calibrated_ml":

        gates.true(

            report,

            "calibration.separate_fit_partition",
        )

        gates.true(

            report,

            "calibration.common_raw_sample",
        )

        evaluate_bootstrap_gates(

            report,

            gates,

            policy,

            horizon,

            prefix="calibration.bootstrap",

            minimum_skill=(
                policy.min_calibration_skill
            ),
        )

        evaluate_loss_consistency(

            report,

            gates,

            horizon,

            prefix="calibration.bootstrap",

            reference_path=(
                "calibration.raw_loss"
            ),
        )

    result = gates.report()

    result.update({

        "scale": scale,

        "target": target,

        "horizon": horizon,

        "candidate": candidate,

        "evaluation_id": evaluation_id,
    })

    return result


# =====================================================
# MODEL SELECTION
# =====================================================

def select_duration_model(
    reports,
    scale,
    target,
    policy=None,
):

    policy = policy or AcceptancePolicy()

    horizon = validate_context(
        scale,
        target,
    )

    if not isinstance(reports, dict):
        raise ValueError("Invalid candidate reports")

    decisions = {}

    baseline = reports.get("baseline")

    raw = reports.get("raw_ml")

    for candidate in VALID_CANDIDATES:

        report = reports.get(candidate)

        if report is None:

            decisions[candidate] = {

                "accepted": False,

                "failed_gates": [
                    "missing_candidate"
                ],
            }

            continue

        result = evaluate_candidate(

            report,

            scale,

            target,

            candidate,

            policy,
        )

        comparison_failures = []

        # All ML comparisons must reference
        # the supplied baseline evaluation.

        if candidate != "baseline":

            if not isinstance(baseline, dict):

                comparison_failures.append(
                    "missing_baseline_reference"
                )

            else:

                if (

                    report.get("evaluation_id")

                    != baseline.get("evaluation_id")
                ):

                    comparison_failures.append(
                        "baseline_sample_mismatch"
                    )

                reference_loss = get_value(

                    report,

                    "metrics.baseline_loss",
                )

                actual_loss = get_value(

                    baseline,

                    "metrics.primary_loss",
                )

                if not (

                    is_number(reference_loss)

                    and is_number(actual_loss)

                    and math.isclose(

                        reference_loss,

                        actual_loss,

                        abs_tol=1e-9,

                        rel_tol=1e-7,
                    )
                ):

                    comparison_failures.append(
                        "baseline_loss_mismatch"
                    )

                # The reference must be valid,
                # even if its predictive quality
                # is too poor for deployment.

                reference_gates = GateCollector()

                evaluate_common_gates(

                    baseline,

                    reference_gates,

                    policy,
                )

                if (

                    not reference_gates.passed

                    or baseline.get("scale") != scale

                    or baseline.get("target") != target

                    or baseline.get("horizon") != horizon

                    or baseline.get("candidate") != "baseline"

                    or baseline.get("primary_metric")
                    != report.get("primary_metric")
                ):

                    comparison_failures.append(
                        "invalid_baseline_reference"
                    )

        if candidate == "calibrated_ml":

            if not isinstance(raw, dict):

                comparison_failures.append(
                    "missing_raw_reference"
                )

            else:

                raw_loss = get_value(

                    raw,

                    "metrics.primary_loss",
                )

                claimed_raw_loss = get_value(

                    report,

                    "calibration.raw_loss",
                )

                if (

                    report.get("evaluation_id")

                    != raw.get("evaluation_id")
                ):

                    comparison_failures.append(
                        "raw_sample_mismatch"
                    )

                if not (

                    is_number(raw_loss)

                    and is_number(claimed_raw_loss)

                    and math.isclose(

                        raw_loss,

                        claimed_raw_loss,

                        abs_tol=1e-9,

                        rel_tol=1e-7,
                    )
                ):

                    comparison_failures.append(
                        "raw_loss_mismatch"
                    )

                reference_gates = GateCollector()

                evaluate_common_gates(

                    raw,

                    reference_gates,

                    policy,
                )

                if (

                    not reference_gates.passed

                    or raw.get("scale") != scale

                    or raw.get("target") != target

                    or raw.get("horizon") != horizon

                    or raw.get("candidate") != "raw_ml"

                    or raw.get("primary_metric")
                    != report.get("primary_metric")
                ):

                    comparison_failures.append(
                        "invalid_raw_reference"
                    )

        if comparison_failures:

            result["accepted"] = False

            result["failed_gates"].extend(
                comparison_failures
            )

            for failure in comparison_failures:

                result["gates"].append({

                    "name": failure,

                    "passed": False,

                    "actual": None,

                    "requirement": (
                        "valid matching reference"
                    ),

                    "reason": failure,
                })

            result["total_gates"] += len(
                comparison_failures
            )

        decisions[candidate] = result

    selected = "abstain"

    for candidate in VALID_CANDIDATES:

        if decisions[candidate]["accepted"]:

            selected = candidate

            break

    return {

        "version": MODEL_VERSION,

        "scale": scale,

        "target": target,

        "horizon": horizon,

        "selected": selected,

        "prediction_enabled": (
            selected != "abstain"
        ),

        "policy": asdict(policy),

        "candidates": decisions,
    }


# =====================================================
# SEPARATE CONFORMAL INTERVAL GATE
# =====================================================

def evaluate_conformal_intervals(
    report,
    scale,
    policy=None,
):

    policy = policy or AcceptancePolicy()

    horizon = validate_context(
        scale,
        "pivot",
    )

    gates = GateCollector()

    evaluate_common_gates(

        report,

        gates,

        policy,
    )

    gates.true(

        report,

        "calibration.separate_fit_partition",
    )

    gates.true(

        report,

        "calibration.common_raw_sample",
    )

    gates.probability_minimum(

        report,

        "metrics.coverage_50",

        policy.min_coverage_50,
    )

    gates.probability_minimum(

        report,

        "metrics.coverage_80",

        policy.min_coverage_80,
    )

    gates.maximum(

        report,

        "metrics.mean_width_80",

        horizon * policy.max_width_ratio_80,
    )

    gates.zero(

        report,

        "metrics.interval_nesting_violations",
    )

    gates.true(

        report,

        "metrics.duration_bounds_valid",
    )

    # Both interval levels must independently
    # improve their interval score.

    for level in ("50", "80"):

        evaluate_bootstrap_gates(

            report,

            gates,

            policy,

            horizon,

            prefix=f"intervals.{level}.bootstrap",

            minimum_skill=0.0,
        )

        evaluate_loss_consistency(

            report,

            gates,

            horizon,

            prefix=f"intervals.{level}.bootstrap",

            loss_path=(
                f"intervals.{level}.calibrated_score"
            ),

            reference_path=(
                f"intervals.{level}.raw_score"
            ),
        )

    result = gates.report()

    result["scale"] = scale

    result["horizon"] = horizon

    result["candidate"] = "conformal_intervals"

    return result


# =====================================================
# COMPLETE ACCEPTANCE MATRIX
# =====================================================

def build_acceptance_matrix(
    reports,
    policy=None,
):

    policy = policy or AcceptancePolicy()

    matrix = {}

    for scale in SCALE_HORIZONS:

        matrix[scale] = {}

        for target in VALID_TARGETS:

            candidates = (

                reports

                .get(scale, {})

                .get(target, {})
            )

            matrix[scale][target] = (

                select_duration_model(

                    reports=candidates,

                    scale=scale,

                    target=target,

                    policy=policy,
                )
            )

    return matrix


# =====================================================
# REPORT PERSISTENCE
# =====================================================

def json_safe(value):

    if isinstance(value, dict):

        return {

            str(key): json_safe(item)

            for key, item in value.items()
        }

    if isinstance(value, (tuple, list)):

        return [
            json_safe(item)
            for item in value
        ]

    if isinstance(value, bool):

        return value

    if isinstance(value, Integral):

        return int(value)

    if isinstance(value, Real):

        return (

            float(value)

            if math.isfinite(float(value))

            else None
        )

    return value


def save_acceptance_report(
    report,
    path,
):

    path = Path(path)

    path.parent.mkdir(

        parents=True,

        exist_ok=True,
    )

    temporary = path.with_suffix(

        path.suffix + ".tmp"
    )

    temporary.write_text(

        json.dumps(

            json_safe(report),

            indent=2,

            allow_nan=False,
        ),

        encoding="utf-8",
    )

    temporary.replace(path)

    return path
