"""Train and evaluate swing-classifier candidates on walk-forward folds."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.swing_classifier.experiments import swing_params_for_experiment
from ml.swing_classifier.production.predictor import decompose_test_metrics
from ml.swing_classifier.production.walk_forward import WalkForwardFold, iter_folds, slice_candles
from ml.swing_classifier.train import WalkForwardSplitBounds, train_swing_classifier


def fold_to_split_bounds(fold: WalkForwardFold) -> WalkForwardSplitBounds:
    return WalkForwardSplitBounds(
        train_start_ms=fold.train_start_ms,
        train_end_ms=fold.train_end_ms,
        cal_end_ms=fold.cal_end_ms,
        test_start_ms=fold.test_start_ms,
        test_end_ms=fold.test_end_ms,
    )


def candles_up_to_fold_end(candles: pd.DataFrame, fold: WalkForwardFold) -> pd.DataFrame:
    """History through the fold test horizon (features need prior bars)."""

    frame = candles.sort_values("open_time_ms").reset_index(drop=True)
    return frame.loc[frame["open_time_ms"] < fold.test_end_ms].reset_index(drop=True)


def scale_metrics_from_report(report: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    decomposed = decompose_test_metrics(report)
    for scale in report.get("scales") or []:
        name = scale.get("name")
        test = scale.get("test") or {}
        out[name] = {
            "combined": {
                "log_loss": test.get("log_loss"),
                "skill": test.get("skill"),
                "balanced_accuracy": test.get("balanced_accuracy"),
                "macro_f1": test.get("macro_f1"),
            },
            "tasks": decomposed.get(name, {}),
            "test_rows": (scale.get("splits") or {}).get("test", {}).get("rows"),
        }
    return out


def train_candidate_fold(
    experiment_id: str,
    candles: pd.DataFrame,
    fold: WalkForwardFold,
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
    regime_path: str | None = "models/regime_detector",
    save_dir: Path | None = None,
) -> dict[str, Any]:
    window = candles_up_to_fold_end(candles, fold)
    base_params, _preset = swing_params_for_experiment(experiment_id, regime_path=regime_path)
    params = replace(
        base_params,
        walk_forward_split=fold_to_split_bounds(fold),
        experiment_id=f"{experiment_id}_wf{fold.index}",
    )
    classifier = train_swing_classifier(
        window,
        swing_params=params,
        symbol=symbol,
        timeframe=timeframe,
        training_days=None,
    )
    report = classifier.report or {}
    if save_dir is not None:
        classifier.save(save_dir)
    return {
        "experiment_id": experiment_id,
        "fold_index": fold.index,
        "gate_passed": (report.get("gate") or {}).get("passed"),
        "scale_metrics": scale_metrics_from_report(report),
        "series_rows": int(len(window)),
    }


def synthesize_release_1_2_0(
    training_by_candidate: dict[str, Any],
    release_scales: dict[str, Any],
) -> dict[str, Any]:
    """Per-fold combined metrics using each scale's configured source experiment."""

    fold_to_rows: dict[int, dict[str, Any]] = {}
    for scale_name, scale_spec in release_scales.items():
        source = str(scale_spec.get("source_experiment", ""))
        candidate = training_by_candidate.get(source) or {}
        for fold_row in candidate.get("folds") or []:
            if fold_row.get("status") != "ok":
                continue
            index = int(fold_row["fold_index"])
            combined = (
                (fold_row.get("scale_metrics") or {}).get(scale_name, {}).get("combined") or {}
            )
            fold_to_rows.setdefault(index, {})[scale_name] = combined
    per_fold = [{"fold_index": idx, "scales": fold_to_rows[idx]} for idx in sorted(fold_to_rows)]
    pseudo_results: list[dict[str, Any]] = []
    for idx in sorted(fold_to_rows):
        for scale_name, combined in fold_to_rows[idx].items():
            pseudo_results.append(
                {
                    "scale_metrics": {
                        scale_name: {"combined": combined},
                    }
                }
            )
    by_scale: dict[str, Any] = {}
    for scale_name in release_scales:
        rows = [
            fold_to_rows[idx][scale_name]
            for idx in sorted(fold_to_rows)
            if scale_name in fold_to_rows[idx]
        ]
        if not rows:
            continue
        skills = [float(row["skill"]) for row in rows if row.get("skill") is not None]
        losses = [float(row["log_loss"]) for row in rows if row.get("log_loss") is not None]
        arr = np.asarray(skills, dtype=np.float64) if skills else np.array([])
        by_scale[scale_name] = {
            "skill_mean": float(arr.mean()) if arr.size else None,
            "skill_median": float(np.median(arr)) if arr.size else None,
            "skill_worst": float(arr.min()) if arr.size else None,
            "skill_best": float(arr.max()) if arr.size else None,
            "positive_skill_folds": int(np.sum(arr > 0)) if arr.size else 0,
            "fold_count": len(rows),
            "log_loss_mean": float(np.mean(losses)) if losses else None,
            "source_experiment": release_scales[scale_name].get("source_experiment"),
        }
    return {"per_fold": per_fold, "aggregate": by_scale}


def aggregate_candidate_folds(fold_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean/median/worst skill and log loss per scale across folds."""

    scales: set[str] = set()
    for row in fold_results:
        scales.update((row.get("scale_metrics") or {}).keys())
    summary: dict[str, Any] = {}
    for scale in sorted(scales):
        skills = []
        losses = []
        positive = 0
        for row in fold_results:
            metrics = (row.get("scale_metrics") or {}).get(scale, {}).get("combined") or {}
            skill = metrics.get("skill")
            loss = metrics.get("log_loss")
            if skill is not None and np.isfinite(skill):
                skills.append(float(skill))
                if skill > 0:
                    positive += 1
            if loss is not None and np.isfinite(loss):
                losses.append(float(loss))
        if not skills:
            continue
        arr = np.asarray(skills, dtype=np.float64)
        summary[scale] = {
            "skill_mean": float(arr.mean()),
            "skill_median": float(np.median(arr)),
            "skill_std": float(arr.std()),
            "skill_worst": float(arr.min()),
            "skill_best": float(arr.max()),
            "positive_skill_folds": int(positive),
            "fold_count": len(skills),
            "log_loss_mean": float(np.mean(losses)) if losses else None,
        }
    return summary


def run_walk_forward_training(
    candles: pd.DataFrame,
    folds: list[WalkForwardFold],
    candidate_ids: list[str],
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
    regime_path: str | None = "models/regime_detector",
    output_root: Path,
    save_models: bool = True,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    candidates_report: dict[str, Any] = {}
    for experiment_id in candidate_ids:
        fold_rows: list[dict[str, Any]] = []
        for fold in folds:
            save_dir = None
            if save_models:
                save_dir = output_root / experiment_id / f"fold_{fold.index:02d}"
            try:
                result = train_candidate_fold(
                    experiment_id,
                    candles,
                    fold,
                    symbol=symbol,
                    timeframe=timeframe,
                    regime_path=regime_path,
                    save_dir=save_dir,
                )
                result["status"] = "ok"
            except Exception as exc:
                result = {
                    "experiment_id": experiment_id,
                    "fold_index": fold.index,
                    "status": "error",
                    "error": str(exc),
                }
            fold_rows.append(result)
        candidates_report[experiment_id] = {
            "folds": fold_rows,
            "aggregate": aggregate_candidate_folds([row for row in fold_rows if row.get("status") == "ok"]),
        }
    return candidates_report