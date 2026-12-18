"""Experiment 1.1.6-D diagnostics — prevalence, AUC checks, structural integration."""

from __future__ import annotations

from typing import Any

import numpy as np

from ml.swing_classifier.calibrate import CLASS_INDEX
from ml.swing_classifier.evaluate import log_loss, probability_skill
from ml.swing_classifier.multi_horizon.dataset import targets_for_horizons


def event_prevalence_by_horizon(
    confirm_bars: np.ndarray,
    horizons: tuple[int, ...],
    masks: dict[str, np.ndarray],
) -> dict[str, list[dict]]:
    """Positive-event rate per horizon on each chronological split."""

    targets = targets_for_horizons(confirm_bars, horizons)
    report: dict[str, list[dict]] = {}
    for split in ("fit", "validation", "calibration", "test"):
        block = masks[split]
        rows: list[dict] = []
        for horizon in horizons:
            y = targets[int(horizon)][block]
            prevalence = float(y.mean()) if y.size else 0.0
            rows.append({"horizon": int(horizon), "event_prevalence": prevalence, "rows": int(y.size)})
        report[split] = rows
    return report


def structural_integration_report(
    y_test: np.ndarray,
    *,
    combined_log_loss: float,
    flat_five_class_log_loss: float,
    mh_event_log_loss: float,
    hierarchical_event_log_loss: float | None,
    reference_horizon: int,
) -> dict[str, Any]:
    """Compare integrated multi-horizon event mass with structural heads (1.1.6-D6)."""

    y_event = (np.asarray(y_test, dtype=np.int64) != CLASS_INDEX["no_swing"]).astype(np.int64)
    prevalence = float(y_event.mean()) if y_event.size else 0.0
    baseline = float(
        -(
            prevalence * np.log(prevalence + 1e-15)
            + (1 - prevalence) * np.log(1 - prevalence + 1e-15)
        )
    )
    flat_skill = probability_skill(flat_five_class_log_loss, baseline)
    combined_skill = probability_skill(combined_log_loss, baseline)
    mh_event_skill = probability_skill(mh_event_log_loss, baseline)
    report: dict[str, Any] = {
        "reference_horizon": int(reference_horizon),
        "combined_log_loss": float(combined_log_loss),
        "flat_five_class_log_loss": float(flat_five_class_log_loss),
        "mh_reference_event_log_loss": float(mh_event_log_loss),
        "mh_reference_event_skill": float(mh_event_skill),
        "combined_vs_flat_log_loss_delta": float(flat_five_class_log_loss - combined_log_loss),
        "combined_vs_flat_skill_delta": float(combined_skill - flat_skill),
        "event_prevalence_test": prevalence,
    }
    if hierarchical_event_log_loss is not None:
        hier_skill = probability_skill(hierarchical_event_log_loss, baseline)
        report["hierarchical_event_log_loss"] = float(hierarchical_event_log_loss)
        report["hierarchical_event_skill"] = float(hier_skill)
        report["mh_vs_hierarchical_event_log_loss_delta"] = float(
            hierarchical_event_log_loss - mh_event_log_loss
        )
        report["combined_vs_hierarchical_event_log_loss_delta"] = float(
            hierarchical_event_log_loss - combined_log_loss
        )
    return report


def verify_pr_auc_consistency(metrics_rows: list[dict], *, tolerance: float = 1e-5) -> list[dict]:
    """Return per-horizon AUC verification rows (1.1.6-D1)."""

    checks: list[dict] = []
    for row in metrics_rows:
        pr = row.get("pr_auc")
        trap = row.get("pr_auc_trap")
        sk = row.get("pr_auc_sklearn", pr)
        if pr is None or sk is None:
            continue
        delta = abs(float(pr) - float(sk))
        trap_delta = abs(float(trap) - float(sk)) if trap is not None else None
        entry = {
            "horizon": row.get("horizon"),
            "pr_auc": float(pr),
            "pr_auc_sklearn": float(sk),
            "abs_delta": delta,
            "within_tolerance": delta <= tolerance,
        }
        if trap_delta is not None:
            entry["pr_auc_trap"] = float(trap)
            entry["trap_abs_delta"] = trap_delta
            entry["trap_within_tolerance"] = trap_delta <= 0.01
        checks.append(entry)
    return checks