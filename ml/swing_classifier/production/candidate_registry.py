"""Load and rank experiment candidates for per-scale model selection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ml.swing_classifier.experiments import load_evaluation_report


@dataclass(frozen=True)
class ScaleCandidate:
    experiment_id: str
    scale: str
    log_loss: float
    skill: float
    balanced_accuracy: float | None
    event_log_loss: float | None
    event_skill: float | None
    multi_horizon_ref_skill: float | None
    hierarchical: bool


def _metric(scale_report: dict[str, Any], *keys: str, default: float | None = None) -> float | None:
    block: Any = scale_report
    for key in keys:
        if not isinstance(block, dict):
            return default
        block = block.get(key)
    if block is None:
        return default
    try:
        return float(block)
    except (TypeError, ValueError):
        return default


def load_scale_candidate(experiment_dir: Path, scale_name: str) -> ScaleCandidate | None:
    try:
        report = load_evaluation_report(experiment_dir)
    except Exception:
        return None
    scale_report = next((row for row in report.get("scales", []) if row.get("name") == scale_name), None)
    if scale_report is None:
        return None
    hm = scale_report.get("hierarchical_metrics") or {}
    mh = scale_report.get("multi_horizon") or {}
    ref = mh.get("reference_horizon_metrics") or {}
    flags = report.get("feature_flags") or report.get("experiment", {}).get("swing_params") or {}
    return ScaleCandidate(
        experiment_id=str(report.get("experiment", {}).get("id", experiment_dir.name)),
        scale=scale_name,
        log_loss=float(_metric(scale_report, "test", "log_loss") or float("inf")),
        skill=float(_metric(scale_report, "test", "skill") or float("-inf")),
        balanced_accuracy=_metric(scale_report, "test", "balanced_accuracy"),
        event_log_loss=hm.get("event_log_loss"),
        event_skill=hm.get("event_skill"),
        multi_horizon_ref_skill=ref.get("skill"),
        hierarchical=bool(flags.get("hierarchical")),
    )


def rank_candidates(
    experiments_root: Path,
    experiment_ids: Iterable[str],
    scale_name: str,
) -> list[ScaleCandidate]:
    rows: list[ScaleCandidate] = []
    for exp_id in experiment_ids:
        candidate = load_scale_candidate(experiments_root / exp_id, scale_name)
        if candidate is not None:
            rows.append(candidate)
    rows.sort(key=lambda row: (row.log_loss, -row.skill))
    return rows


def auto_select_source(
    experiments_root: Path,
    experiment_ids: Iterable[str],
    scale_name: str,
    *,
    log_loss_tolerance: float = 0.002,
) -> ScaleCandidate | None:
    ranked = rank_candidates(experiments_root, experiment_ids, scale_name)
    if not ranked:
        return None
    best = ranked[0]
    for row in ranked[1:]:
        if row.log_loss <= best.log_loss + log_loss_tolerance and not row.hierarchical and best.hierarchical:
            return row
    return best