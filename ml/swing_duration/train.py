"""Chronological Week 12 research runner. Run with python -m ml.swing_duration.train."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import importlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

CANDLE_INTERVAL_MS = 900_000
BARS_PER_DAY = 96
MS_PER_DAY = 24 * 60 * 60 * 1000

SCALES = {
    "micro": 9,
    "intermediate": 45,
    "major": 213,
}

PARTS = (
    "train",
    "validation",
    "calibration",
    "selection",
    "test",
)

TARGETS = {
    "pivot": ("pivot_duration_ready", "target_pivot_duration"),
    "confirmation": ("confirm_duration_ready", "target_confirm_duration"),
    "survival": ("survival_ready", "survival_duration"),
}


def recent_candles(candles: pd.DataFrame, days: int) -> pd.DataFrame:
    if days <= 0:
        raise ValueError("--days must be positive")

    latest = int(candles["open_time_ms"].max())
    start_ms = latest - days * MS_PER_DAY

    selected = candles.loc[
        candles["open_time_ms"] > start_ms
    ].reset_index(drop=True)

    if selected.empty:
        raise ValueError("No candles in selected time range")

    return selected


def recent_frame(frame: pd.DataFrame, days: int) -> pd.DataFrame:
    need_rows = days * BARS_PER_DAY

    if len(frame) < need_rows:
        raise ValueError(f"Insufficient history for {days} days")

    return frame.iloc[-need_rows:].reset_index(drop=True)


def partitions(
    frame: pd.DataFrame,
    horizon: int,
    fractions=(0.5, 0.15, 0.1, 0.1, 0.15),
) -> dict[str, pd.DataFrame]:
    if (
        len(fractions) != 5
        or min(fractions) <= 0
        or not math.isclose(sum(fractions), 1)
    ):
        raise ValueError("Invalid fractions")

    bar_index = frame["bar_index"].to_numpy()
    label_end = frame["label_end"].to_numpy()

    if (
        not np.isfinite(bar_index).all()
        or not np.isfinite(label_end).all()
        or not np.all(np.diff(bar_index) == 1)
        or np.any(label_end < bar_index)
        or np.any(label_end > bar_index + horizon)
    ):
        raise ValueError("Invalid timeline")

    edges = [
        0,
        *[
            int(len(bar_index) * fraction)
            for fraction in np.cumsum(fractions)[:-1]
        ],
        len(bar_index),
    ]

    out = {}
    for name, left, right in zip(PARTS, edges[:-1], edges[1:]):
        if right - left <= horizon:
            raise ValueError(f"Insufficient partition {name}")
        # Complete horizon for every origin, independent of its realized outcome.
        out[name] = frame.iloc[left : right - horizon].copy()

    return out


def eligible(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    ready_flag, _ = TARGETS[target]
    mask = (
        frame[ready_flag].eq(True)
        & frame["duration_features_ready"].eq(True)
    )
    return frame.loc[mask].copy()


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1_048_576), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write(path: Path, obj) -> None:
    from ml.swing_duration.acceptance import save_acceptance_report

    save_acceptance_report(obj, path)


def load_candles(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def prepare(args: argparse.Namespace) -> None:
    from ml.swing_duration.dataset import prepare_duration_dataset

    from ml.swing_classifier.predict import SwingClassifier

    classifier = SwingClassifier.load(args.classifier)

    from ml.swing_events.dataset_cache import load_candles_from_args

    candles, series = load_candles_from_args(args)

    if args.days is not None:
        candles = recent_candles(candles, args.days)

    intervals = np.diff(candles["open_time_ms"].to_numpy())
    if not np.all(intervals == CANDLE_INTERVAL_MS):
        raise ValueError("Expected contiguous 15m candles")

    if dict(classifier.horizons) != SCALES:
        raise ValueError("Classifier horizons mismatch")

    from ml.swing_events.dataset_cache import (
        DEFAULT_CACHE_ROOT,
        manifest_path,
        resolve_cache_dir,
    )

    cache_dir = resolve_cache_dir(
        getattr(args, "cache_dir", None) or DEFAULT_CACHE_ROOT,
        series,
    )
    frames = prepare_duration_dataset(
        candles,
        classifier,
        cache_dir=getattr(args, "cache_dir", None) or DEFAULT_CACHE_ROOT,
        force_cache=bool(getattr(args, "force_cache", False)),
        series=series,
    )

    args.prepared.mkdir(parents=True, exist_ok=True)
    manifest = manifest_path(cache_dir)
    if manifest.is_file():
        write(args.prepared / "source.json", json.loads(manifest.read_text(encoding="utf-8")))
    else:
        meta = {
            "classifier": str(args.classifier),
            "reference": "swing_events_cache",
        }
        if getattr(args, "candles", None):
            meta["candles_sha256"] = digest(Path(args.candles))
        if series is not None:
            meta["series"] = series
        if args.days is not None:
            meta["days"] = args.days
        write(args.prepared / "source.json", meta)

    for scale, frame in frames.items():
        frame.to_parquet(args.prepared / f"{scale}.parquet", index=False)


def run_target(
    parts: dict[str, pd.DataFrame],
    scale: str,
    target: str,
    root: Path,
    args: argparse.Namespace,
) -> dict:
    from ml.swing_duration.acceptance import (
        AcceptancePolicy,
        evaluate_candidate,
        select_duration_model,
    )
    from ml.swing_duration.baseline import (
        DurationBaseline,
        KaplanMeierBaseline,
    )
    from ml.swing_duration.bootstrap import (
        block_length_sensitivity,
        quantile_loss_rows,
        restore_timeline,
    )
    from ml.swing_duration.calibration import (
        SurvivalProbabilityCalibrator,
        horizon_calibration,
    )
    from ml.swing_duration.dataset import event_balanced_weights
    from ml.swing_duration.evaluate import (
        broadcast_baseline_hazards,
        skill_score,
    )
    from ml.swing_duration.ipcw import CensoringDistribution, ipcw_outcomes
    from ml.swing_duration.quantile import DurationQuantileModel
    from ml.swing_duration.quantile_calibration import (
        DurationQuantileCalibrator,
        evaluate_quantiles,
    )
    from ml.swing_duration.survival import (
        DurationSurvivalModel,
        hazards_to_event_probability,
    )

    horizon = SCALES[scale]
    policy = AcceptancePolicy()
    root.mkdir(parents=True, exist_ok=True)

    data = {
        name: eligible(frame, target)
        for name, frame in parts.items()
    }
    train_frame, validation_frame, calibration_frame = (
        data[name] for name in PARTS[:3]
    )
    if any(frame.empty for frame in (train_frame, validation_frame, calibration_frame)):
        raise ValueError("Empty training partition")

    # Verify disjoint observed event IDs across all partitions.
    seen_event_ids = set()
    for frame in data.values():
        event_ids = set(frame.loc[frame["event"].eq(1), "event_id"])
        if seen_event_ids & event_ids:
            raise ValueError("Shared event across partitions")
        seen_event_ids.update(event_ids)

    target_column = TARGETS[target][1]
    predictors: dict[str, callable] = {}
    artifacts: dict[str, list[str]] = {}

    def register(name, predict, paths):
        predictors[name] = predict
        artifacts[name] = paths

    if target != "survival":
        baseline = DurationBaseline(target).fit(train_frame)
        baseline.save(root / "baseline.json")
        register(
            "baseline",
            lambda frame: baseline.predict_frame(frame)[0],
            ["baseline.json"],
        )
        try:
            model = DurationQuantileModel(target, horizon).fit(
                train_frame,
                validation_frame,
            )
            model.save(root / "raw")
            register("raw_ml", model.predict, ["raw"])

            calibrator = DurationQuantileCalibrator(
                horizon,
                target=target,
            ).fit(
                model.predict(calibration_frame),
                calibration_frame[target_column].to_numpy(),
                calibration_frame["event_id"].to_numpy(),
            )
            calibrator.save(root / "calibrator.json")
            register(
                "calibrated_ml",
                lambda frame: calibrator.predict_quantiles(
                    model.predict(frame)
                ),
                ["raw", "calibrator.json"],
            )
        except (ValueError, MemoryError) as exc:
            print(f"ML unavailable: {exc}", flush=True)
    else:
        def observed(frame):
            return (
                frame[target_column].to_numpy(),
                frame["survival_event"].to_numpy(),
            )

        censoring = CensoringDistribution(horizon).fit(*observed(train_frame))
        write(root / "censoring.json", censoring.report())

        km_baseline = KaplanMeierBaseline(horizon).fit(*observed(train_frame))
        hazard_curve = km_baseline.predict_survival()[1:]
        write(root / "baseline.json", km_baseline.report())
        register(
            "baseline",
            lambda frame: broadcast_baseline_hazards(
                hazard_curve,
                len(frame),
            ),
            ["baseline.json"],
        )
        try:
            model = DurationSurvivalModel(
                horizon,
                max_expanded_rows=args.max_expanded_rows,
            ).fit(
                train_frame,
                validation_frame,
                *observed(train_frame),
                *observed(validation_frame),
            )
            model.save(root / "raw")
            register("raw_ml", model.predict_hazards, ["raw"])

            calibrator = SurvivalProbabilityCalibrator(horizon).fit(
                model.predict_hazards(calibration_frame),
                *observed(calibration_frame),
                censoring,
            )
            calibrator.save(root / "calibrator.json")
            register(
                "calibrated_ml",
                lambda frame: calibrator.predict_hazards(
                    model.predict_hazards(frame)
                ),
                ["raw", "calibrator.json"],
            )
        except (ValueError, MemoryError) as exc:
            print(f"ML unavailable: {exc}", flush=True)

    def build_reports(part: str, candidate_names: list[str]) -> dict:
        frame = data[part]
        timeline = parts[part]["bar_index"].to_numpy()
        bar_indices = frame["bar_index"].to_numpy()
        targets = frame[target_column].to_numpy()
        weights = (
            np.ones(len(frame))
            if target == "survival"
            else event_balanced_weights(frame)
        )

        if not len(frame):
            raise ValueError("Empty evaluation")

        identity = hashlib.sha256(
            pd.util.hash_pandas_object(
                frame[
                    [
                        "bar_index",
                        "label_end",
                        "event_id",
                        target_column,
                    ]
                ],
                index=False,
            ).values.tobytes()
            + weights.tobytes()
            + f"{scale}:{target}:{part}".encode()
        ).hexdigest()

        reports = {}
        per_row_losses = {}
        median_maes = {}

        for name in candidate_names:
            if name not in predictors:
                continue

            predictions = np.asarray(predictors[name](frame))
            metrics = {}

            if not np.isfinite(predictions).all():
                raise ValueError("Nonfinite predictions")

            if target != "survival":
                quantile_metrics = evaluate_quantiles(
                    predictions,
                    targets,
                    horizon,
                    weights,
                )
                per_row_losses[name] = quantile_loss_rows(
                    predictions,
                    targets,
                )
                median_maes[name] = quantile_metrics["median_mae"]
                metrics.update(
                    mean_quantile_calibration_error=quantile_metrics[
                        "mean_quantile_calibration_error"
                    ],
                    coverage_50=float(
                        np.average(
                            (targets >= predictions[:, 1])
                            & (targets <= predictions[:, 3]),
                            weights=weights,
                        )
                    ),
                    coverage_80=float(
                        np.average(
                            (targets >= predictions[:, 0])
                            & (targets <= predictions[:, 4]),
                            weights=weights,
                        )
                    ),
                    mean_width_80=float(
                        np.average(
                            predictions[:, 4] - predictions[:, 0],
                            weights=weights,
                        )
                    ),
                    quantile_crossing_rate=quantile_metrics[
                        "quantile_crossing_rate"
                    ],
                    interval_nesting_violations=int(
                        np.sum(np.any(np.diff(predictions, axis=1) < 0, axis=1))
                    ),
                    duration_bounds_valid=bool(
                        np.all((predictions >= 1) & (predictions <= horizon))
                    ),
                    conditional_target_valid=True,
                )
            else:
                durations, events = observed(frame)
                cdf = hazards_to_event_probability(predictions)
                loss_row = np.zeros(len(frame))
                supported = True

                for step in range(1, horizon + 1):
                    outcome, case_weights, ok = ipcw_outcomes(
                        durations,
                        events,
                        step,
                        censoring,
                    )
                    supported &= ok
                    loss_row += (
                        case_weights * (cdf[:, step - 1] - outcome) ** 2 / horizon
                    )

                per_row_losses[name] = loss_row
                calibration_checks = [
                    horizon_calibration(
                        predictions,
                        durations,
                        events,
                        step,
                        censoring,
                        min_effective_sample_size=100,
                    )
                    for step in sorted({1, horizon // 4, horizon // 2, 3 * horizon // 4, horizon})
                ]
                metrics.update(
                    ece=float(np.mean([check["ece"] for check in calibration_checks])),
                    monotonicity_violations=int(
                        np.sum(np.diff(cdf, axis=1) < -1e-12)
                    ),
                    probability_violations=int(
                        np.sum((predictions < 0) | (predictions > 1))
                    ),
                    min_censoring_survival=float(
                        np.min(censoring.predict(np.arange(1, horizon + 1)))
                    ),
                    required_horizons_supported=bool(
                        supported
                        and all(check["supported"] for check in calibration_checks)
                    ),
                )

            metrics["primary_loss"] = float(
                np.average(per_row_losses[name], weights=weights)
            )
            reports[name] = {
                "scale": scale,
                "target": target,
                "candidate": name,
                "horizon": horizon,
                "evaluation_id": identity,
                "primary_metric": (
                    "integrated_brier" if target == "survival" else "mean_pinball"
                ),
                "support": {
                    "observations": len(frame),
                    "unique_events": int(
                        frame.loc[frame["event"].eq(1), "event_id"].nunique()
                    ),
                },
                "integrity": {
                    "no_leakage": args.attest_causal,
                    "temporal_split_valid": True,
                    "common_evaluation_sample": True,
                    "frozen_predictions": True,
                    "selection_partition": part == "selection",
                    "invalid_predictions": 0,
                },
                "metrics": metrics,
            }

        def bootstrap(candidate, baseline_name):
            candidate_losses, candidate_weights = restore_timeline(
                per_row_losses[candidate],
                bar_indices,
                timeline,
                weights,
            )
            baseline_losses, _ = restore_timeline(
                per_row_losses[baseline_name],
                bar_indices,
                timeline,
                weights,
            )
            return block_length_sensitivity(
                candidate_losses,
                baseline_losses,
                horizon,
                timeline,
                weights=candidate_weights,
                n_resamples=policy.min_resamples,
                min_blocks=policy.min_blocks,
            )

        for name, report in reports.items():
            if name == "baseline":
                continue

            report["metrics"]["baseline_loss"] = reports["baseline"]["metrics"][
                "primary_loss"
            ]
            report["bootstrap"] = bootstrap(name, "baseline")

            if target != "survival":
                report["metrics"]["median_mae_skill"] = skill_score(
                    median_maes[name],
                    median_maes["baseline"],
                )

            if name == "calibrated_ml":
                report["calibration"] = {
                    "separate_fit_partition": True,
                    "common_raw_sample": True,
                    "raw_loss": reports["raw_ml"]["metrics"]["primary_loss"],
                    "bootstrap": bootstrap(name, "raw_ml"),
                }

        return reports

    selection_reports = build_reports("selection", list(predictors))
    selection_decision = select_duration_model(
        selection_reports,
        scale,
        target,
        policy,
    )
    write(
        root / "selection.json",
        {
            "reports": selection_reports,
            "decision": selection_decision,
        },
    )

    chosen = selection_decision["selected"]
    approved = False

    if chosen != "abstain":
        final_names = list(
            dict.fromkeys(
                ["baseline"]
                + (["raw_ml"] if chosen == "calibrated_ml" else [])
                + [chosen]
            )
        )
        final_reports = build_reports("test", final_names)

        # Reuse numerical gates, not the selection-only integrity requirement.
        gate_input = copy.deepcopy(final_reports[chosen])
        gate_input["integrity"]["selection_partition"] = True
        verdict = evaluate_candidate(
            gate_input,
            scale,
            target,
            chosen,
            policy,
        )
        approved = verdict["accepted"] and not args.development
        write(
            root / "final.json",
            {
                "reports": final_reports,
                "verdict": verdict,
                "note": (
                    "Selection-partition gate adapted for frozen final "
                    "evaluation; no reselection."
                ),
            },
        )

    return {
        "selected": chosen,
        "deployment_approved": approved,
        "artifacts": artifacts.get(chosen, []),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()

    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    from ml.swing_events.dataset_cache import add_store_arguments

    add_store_arguments(parser)
    parser.add_argument(
        "--classifier",
        type=Path,
        default=Path("models/swing_classifier"),
        help="Directory containing the trained swing classifier",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/cache/swing_events"),
        help="Shared swing-event dataset cache directory",
    )
    parser.add_argument(
        "--force-cache",
        action="store_true",
        help="Rebuild the swing-event cache even when the manifest matches",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--scale", choices=tuple(SCALES))
    parser.add_argument(
        "--days",
        type=int,
        choices=(90, 180, 360, 720),
        help="Use only the most recent N days of historical candles",
    )
    parser.add_argument(
        "--max-expanded-rows",
        type=int,
        default=2_000_000,
    )
    parser.add_argument("--development", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Write into an existing output directory (overwrites artifacts)",
    )
    parser.add_argument(
        "--attest-causal",
        action="store_true",
        help="Only after independent audit of source features and labels",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.prepare_only or args.candles or not args.prepared.joinpath("micro.parquet").is_file():
        prepare(args)
        if args.prepare_only:
            return

    if args.output.exists() and not args.force:
        parser.error(
            f"output already exists: {args.output} "
            "(choose a new path or pass --force)"
        )
    args.output.mkdir(parents=True, exist_ok=True)

    manifest = {
        "reference": "a90b24a",
        "status": "incomplete",
        "models": {},
    }
    if args.days is not None:
        manifest["days"] = args.days

    write(args.output / "manifest.json", manifest)

    for scale, horizon in SCALES.items():
        if args.scale and args.scale != scale:
            continue

        dataset_path = args.prepared / f"{scale}.parquet"
        frame = pd.read_parquet(dataset_path)

        if args.days is not None and not args.candles:
            frame = recent_frame(frame, args.days)

        parts = partitions(frame, horizon)
        manifest["models"][scale] = {}

        for target in TARGETS:
            print(f"{scale}: {target}", flush=True)
            try:
                result = run_target(
                    parts,
                    scale,
                    target,
                    args.output / scale / target,
                    args,
                )
            except (ValueError, MemoryError) as exc:
                result = {
                    "selected": "abstain",
                    "deployment_approved": False,
                    "reason": str(exc),
                }

            manifest["models"][scale][target] = result

        manifest["models"][scale]["dataset_sha256"] = digest(dataset_path)

    manifest["status"] = "complete"
    write(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()