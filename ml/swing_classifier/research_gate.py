"""Research acceptance targets for the 1.2.0 experiment lineage (Section 8)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

_DEFAULT_LINEAGE_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "swing_classifier" / "experiments_1_2_0_lineage.json"
)


def load_lineage(path: Path | None = None) -> dict[str, Any]:
    location = path or _DEFAULT_LINEAGE_PATH
    return json.loads(location.read_text(encoding="utf-8"))


def lineage_experiment_ids(lineage: dict[str, Any] | None = None) -> tuple[str, ...]:
    data = lineage or load_lineage()
    return tuple(str(value) for value in data.get("experiment_ids") or ())


def _check(
    *,
    scale: str,
    group: str,
    metric: str,
    value: float | None,
    target: float,
    passed: bool,
    detail: str = "",
) -> dict[str, Any]:
    return {
        "scale": scale,
        "group": group,
        "metric": metric,
        "value": value,
        "target": target,
        "passed": bool(passed),
        "detail": detail,
    }


def _retained_horizon_rows(scale_block: dict[str, Any], retained_count: int) -> list[dict[str, Any]]:
    vm = scale_block.get("validation_metrics") or {}
    mh = vm.get("multi_horizon") or scale_block.get("multi_horizon") or {}
    rows = mh.get("by_horizon") or mh.get("horizon_metrics_calibrated") or mh.get("horizon_metrics") or []
    if not rows:
        return []
    ordered = sorted(rows, key=lambda row: int(row.get("horizon", 0)))
    return ordered[: max(1, int(retained_count))]


def evaluate_research_gate(report: dict[str, Any], *, lineage: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score a ``swing_report.json`` payload against Section 8 targets."""

    data = lineage or load_lineage()
    targets = data.get("validation_targets") or {}
    skill_targets = targets.get("skill") or {}
    bal_targets = targets.get("balanced_accuracy") or {}
    no_swing_recall_min = float(targets.get("no_swing_recall_min", 0.25))
    no_swing_precision_min = float(targets.get("no_swing_precision_min", 0.15))
    no_swing_f1_min = float(targets.get("no_swing_f1_min", 0.0))
    max_predicted_no_swing = float(targets.get("max_predicted_no_swing_rate", 0.40))
    ece_max = targets.get("ece_max")
    retained_count = int(targets.get("retained_horizon_count", 2))
    require_event_skill = bool(targets.get("event_skill_positive_at_retained_horizons", True))
    require_pr_above_prev = bool(targets.get("pr_auc_above_prevalence_baseline", True))

    checks: list[dict[str, Any]] = []
    scales = report.get("scales") or []
    for scale in scales:
        name = str(scale.get("name"))
        test = scale.get("test") or {}
        vm = scale.get("validation_metrics") or {}
        combined_vm = vm.get("combined") or {}

        skill = test.get("skill")
        if skill is not None and name in skill_targets:
            target = float(skill_targets[name])
            checks.append(
                _check(
                    scale=name,
                    group="combined",
                    metric="skill",
                    value=float(skill),
                    target=target,
                    passed=bool(np.isfinite(skill) and float(skill) >= target),
                )
            )

        bal = test.get("balanced_accuracy")
        if bal is not None and name in bal_targets:
            target = float(bal_targets[name])
            checks.append(
                _check(
                    scale=name,
                    group="combined",
                    metric="balanced_accuracy",
                    value=float(bal),
                    target=target,
                    passed=float(bal) >= target,
                )
            )

        no_recall = (test.get("per_class") or {}).get("no_swing", {}).get("recall")
        if no_recall is not None:
            checks.append(
                _check(
                    scale=name,
                    group="no_swing_quality",
                    metric="no_swing_recall",
                    value=float(no_recall),
                    target=no_swing_recall_min,
                    passed=float(no_recall) >= no_swing_recall_min,
                )
            )

        no_precision = (test.get("per_class") or {}).get("no_swing", {}).get("precision")
        if no_precision is None:
            no_precision = combined_vm.get("no_swing_precision")
        if no_precision is not None and no_swing_precision_min > 0:
            checks.append(
                _check(
                    scale=name,
                    group="no_swing_quality",
                    metric="no_swing_precision",
                    value=float(no_precision) if no_precision is not None else None,
                    target=no_swing_precision_min,
                    passed=float(no_precision) >= no_swing_precision_min,
                )
            )

        no_f1 = (test.get("per_class") or {}).get("no_swing", {}).get("f1")
        if no_f1 is not None and no_swing_f1_min > 0:
            checks.append(
                _check(
                    scale=name,
                    group="no_swing_quality",
                    metric="no_swing_f1",
                    value=float(no_f1) if no_f1 is not None else None,
                    target=no_swing_f1_min,
                    passed=float(no_f1) >= no_swing_f1_min,
                )
            )

        predicted_quiet = combined_vm.get("predicted_no_swing_rate")
        if predicted_quiet is not None:
            checks.append(
                _check(
                    scale=name,
                    group="no_swing_quality",
                    metric="predicted_no_swing_rate",
                    value=float(predicted_quiet),
                    target=max_predicted_no_swing,
                    passed=float(predicted_quiet) <= max_predicted_no_swing,
                    detail="reject excessive false no-swing predictions",
                )
            )

        brier = test.get("brier")
        brier_cap = targets.get("brier_max")
        if brier is not None and brier_cap is not None:
            checks.append(
                _check(
                    scale=name,
                    group="calibration",
                    metric="brier",
                    value=float(brier),
                    target=float(brier_cap),
                    passed=float(brier) <= float(brier_cap),
                )
            )

        ece = combined_vm.get("ece")
        if ece is None:
            ece = scale.get("calibration", {}).get("ece")
        if ece is not None and ece_max is not None:
            checks.append(
                _check(
                    scale=name,
                    group="calibration",
                    metric="ece",
                    value=float(ece),
                    target=float(ece_max),
                    passed=float(ece) <= float(ece_max),
                )
            )

        staged = vm.get("staged") or scale.get("hierarchical_metrics") or {}
        cond_dir = staged.get("conditional_direction_bal_acc")
        if cond_dir is not None:
            checks.append(
                _check(
                    scale=name,
                    group="direction",
                    metric="conditional_direction_bal_acc",
                    value=float(cond_dir),
                    target=0.50,
                    passed=float(cond_dir) >= 0.50,
                )
            )

        event_skill = staged.get("event_skill")
        if event_skill is not None:
            checks.append(
                _check(
                    scale=name,
                    group="event",
                    metric="event_skill",
                    value=float(event_skill),
                    target=0.0,
                    passed=bool(np.isfinite(event_skill) and float(event_skill) > 0.0),
                )
            )

        for row in _retained_horizon_rows(scale, retained_count):
            hs = row.get("skill")
            horizon = row.get("horizon")
            if hs is not None and require_event_skill:
                checks.append(
                    _check(
                        scale=name,
                        group="event_horizon",
                        metric=f"event_skill_h{horizon}",
                        value=float(hs),
                        target=0.0,
                        passed=bool(np.isfinite(hs) and float(hs) > 0.0),
                    )
                )
            pr = row.get("pr_auc")
            prevalence = row.get("event_prevalence")
            if pr is not None and prevalence is not None and require_pr_above_prev:
                checks.append(
                    _check(
                        scale=name,
                        group="event_horizon",
                        metric=f"pr_auc_above_prevalence_h{horizon}",
                        value=float(pr),
                        target=float(prevalence),
                        passed=float(pr) >= float(prevalence),
                    )
                )
        family_no_pr = staged.get("family_no_event_pr_auc")
        if family_no_pr is not None:
            quiet_prev = combined_vm.get("actual_no_swing_rate")
            if quiet_prev is not None and require_pr_above_prev:
                checks.append(
                    _check(
                        scale=name,
                        group="event",
                        metric="family_no_event_pr_auc",
                        value=float(family_no_pr),
                        target=float(quiet_prev),
                        passed=float(family_no_pr) >= float(quiet_prev),
                    )
                )

    groups: dict[str, bool] = {}
    for row in checks:
        groups[row["group"]] = groups.get(row["group"], True) and row["passed"]
    passed = all(row["passed"] for row in checks) if checks else False
    return {
        "passed": passed,
        "checks": checks,
        "groups": groups,
        "targets": targets,
    }


def evaluate_walk_forward_research_gate(
    walk_forward_report: dict[str, Any],
    *,
    lineage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate fold stability checks from a walk-forward JSON report."""

    data = lineage or load_lineage()
    targets = data.get("validation_targets") or {}
    min_positive_fold_share = float(targets.get("walk_forward_min_positive_skill_fold_share", 0.6))
    checks: list[dict[str, Any]] = []

    for candidate in walk_forward_report.get("candidates") or []:
        exp_id = str(candidate.get("experiment_id", "?"))
        for scale_summary in candidate.get("scales") or []:
            scale = str(scale_summary.get("scale", "?"))
            fold_count = int(scale_summary.get("fold_count") or 0)
            positive = int(scale_summary.get("positive_skill_folds") or 0)
            share = positive / fold_count if fold_count else 0.0
            checks.append(
                _check(
                    scale=scale,
                    group="walk_forward",
                    metric=f"{exp_id}_positive_skill_fold_share",
                    value=share,
                    target=min_positive_fold_share,
                    passed=share >= min_positive_fold_share,
                    detail=f"{positive}/{fold_count} folds",
                )
            )

    passed = all(row["passed"] for row in checks) if checks else False
    return {"passed": passed, "checks": checks, "targets": targets}


def summarize_research_gate(result: dict[str, Any]) -> str:
    checks = result.get("checks") or []
    lines = [f"research gate {'PASS' if result.get('passed') else 'FAIL'} ({len(checks)} checks)"]
    groups = result.get("groups") or {}
    if groups:
        group_line = ", ".join(f"{name}:{'ok' if ok else 'FAIL'}" for name, ok in sorted(groups.items()))
        lines.append(f"  by group: {group_line}")
    for row in checks:
        mark = "ok" if row["passed"] else "FAIL"
        value = row.get("value")
        value_s = f"{float(value):.4f}" if value is not None and np.isfinite(float(value)) else "n/a"
        target_s = f"{float(row['target']):.4f}"
        detail = f" ({row['detail']})" if row.get("detail") else ""
        group = row.get("group", "combined")
        metric = row.get("metric", "?")
        scale = row.get("scale", "?")
        lines.append(f"  [{mark}] {scale} {group}/{metric}: {value_s} vs {target_s}{detail}")
    return "\n".join(lines)