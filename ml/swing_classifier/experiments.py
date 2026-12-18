"""Train and evaluate swing-classifier roadmap versions in isolation.

Each experiment id (for example ``1.1.2``) maps to a frozen flag profile in
``configs/swing_classifier/experiments.json``. Artifacts land under
``models/swing_classifier/experiments/<id>/`` by default so benchmarks do not
overwrite one another.

Environment variables (optional):

- ``SWING_CLASSIFIER_EXPERIMENT`` — default ``--experiment`` when the CLI omits it.
- ``SWING_CLASSIFIER_EXPERIMENTS_CONFIG`` — path to a custom experiments manifest.
- ``SWING_CLASSIFIER_OUTPUT_ROOT`` — overrides ``output_root`` in the manifest.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from ml.swing_classifier.calibrate import SwingError
from ml.swing_classifier.evaluate import render_report
from ml.swing_classifier.features_contract import assert_experiment_ready
from ml.swing_classifier.train import SwingParams, recent_candles, train_swing_classifier

_DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "configs" / "swing_classifier" / "experiments.json"
_LINEAGE_MANIFEST = (
    Path(__file__).resolve().parents[2] / "configs" / "swing_classifier" / "experiments_1_2_0_lineage.json"
)
_EVENT_LINEAGE_MANIFEST = (
    Path(__file__).resolve().parents[2] / "configs" / "swing_classifier" / "experiments_1_3_0_b_lineage.json"
)
_LINEAGE_MANIFESTS: dict[str, Path] = {
    "1.2.0": _LINEAGE_MANIFEST,
    "1.3.0-B": _EVENT_LINEAGE_MANIFEST,
}
_CORRECTNESS_MANIFEST = (
    Path(__file__).resolve().parents[2] / "configs" / "swing_classifier" / "correctness_1_3_0.json"
)
_USE_MANIFEST_REGIME = object()

_SWING_PARAM_KEYS = frozenset(
    {
        "event_sampling",
        "active_development",
        "maturity_features",
        "hierarchical",
        "swing_history_features",
        "multi_scale_context",
        "multi_horizon_event",
        "multi_horizon_variant",
        "multi_horizon_calibration",
        "multi_horizon_diagnostics",
        "multi_horizon_integration_report",
        "hierarchical_variant",
        "event_head_class_weight",
        "direction_head_class_weight",
        "horizon_grid_scale",
        "staged_head_calibration",
        "retracement_threshold",
        "max_refresh_bars",
        "regime_path",
        "scales",
        "coverage_quantile",
        "train_fraction",
        "calibration_fraction",
        "validation_fraction",
        "n_estimators",
        "learning_rate",
        "num_leaves",
        "min_child_samples",
        "early_stopping_rounds",
        "max_class_weight",
        "seed",
    }
)


def manifest_path() -> Path:
    raw = os.environ.get("SWING_CLASSIFIER_EXPERIMENTS_CONFIG")
    return Path(raw) if raw else _DEFAULT_MANIFEST


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    location = path or manifest_path()
    if not location.is_file():
        raise SwingError(f"experiments manifest not found: {location}")
    return json.loads(location.read_text(encoding="utf-8"))


def output_root(manifest: dict[str, Any] | None = None) -> Path:
    data = manifest or load_manifest()
    override = os.environ.get("SWING_CLASSIFIER_OUTPUT_ROOT")
    root = override or data.get("output_root") or "models/swing_classifier/experiments"
    return Path(root)


def experiment_ids(manifest: dict[str, Any] | None = None) -> tuple[str, ...]:
    data = manifest or load_manifest()
    versions = data.get("versions") or {}
    return tuple(sorted(str(key) for key in versions))


def experiment_spec(experiment_id: str, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    data = manifest or load_manifest()
    versions = data.get("versions") or {}
    if experiment_id not in versions:
        known = ", ".join(sorted(versions))
        raise SwingError(f"unknown experiment {experiment_id!r}; choose from: {known}")
    spec = dict(versions[experiment_id])
    spec["experiment_id"] = experiment_id
    return spec


def load_lineage_manifest(
    path: Path | None = None,
    *,
    lineage_key: str | None = None,
) -> dict[str, Any]:
    if path is not None:
        location = path
    elif lineage_key is not None:
        location = _LINEAGE_MANIFESTS.get(lineage_key)
        if location is None:
            known = ", ".join(sorted(_LINEAGE_MANIFESTS))
            raise SwingError(f"unknown lineage key {lineage_key!r}; choose from: {known}")
    else:
        location = _LINEAGE_MANIFEST
    if not location.is_file():
        raise SwingError(f"lineage manifest not found: {location}")
    return json.loads(location.read_text(encoding="utf-8"))


def lineage_experiment_ids(
    manifest: dict[str, Any] | None = None,
    *,
    lineage_key: str = "1.2.0",
) -> tuple[str, ...]:
    data = manifest or load_lineage_manifest(lineage_key=lineage_key)
    return tuple(str(value) for value in data.get("experiment_ids") or ())


def lineage_manifest_for_experiment(experiment_id: str) -> dict[str, Any] | None:
    for path in _LINEAGE_MANIFESTS.values():
        data = load_lineage_manifest(path)
        ids = tuple(str(value) for value in data.get("experiment_ids") or ())
        if experiment_id in ids:
            return data
    return None


def lineage_spec(experiment_id: str, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    data = manifest or lineage_manifest_for_experiment(experiment_id)
    if data is None:
        raise SwingError(f"no lineage entry for experiment {experiment_id!r}")
    block = (data.get("experiments") or {}).get(experiment_id)
    if not block:
        raise SwingError(f"no lineage metadata for {experiment_id!r}")
    return dict(block)


def all_lineage_experiment_ids() -> tuple[str, ...]:
    ids: list[str] = []
    for key in sorted(_LINEAGE_MANIFESTS):
        ids.extend(lineage_experiment_ids(lineage_key=key))
    return tuple(ids)


def swing_params_for_experiment(
    experiment_id: str,
    *,
    base: SwingParams | None = None,
    manifest: dict[str, Any] | None = None,
    regime_path: Any = _USE_MANIFEST_REGIME,
) -> tuple[SwingParams, int | None]:
    """Build ``SwingParams`` and optional ``training_days`` for one roadmap version."""

    spec = experiment_spec(experiment_id, manifest)
    params = base or SwingParams()
    training_days = spec.get("training_days")
    if training_days is not None:
        training_days = int(training_days)
    overrides: dict[str, Any] = {"experiment_id": experiment_id}
    for key in _SWING_PARAM_KEYS:
        if key in spec:
            overrides[key] = spec[key]
    if regime_path is not _USE_MANIFEST_REGIME:
        overrides["regime_path"] = regime_path
    merged = params.to_dict()
    merged.update(overrides)
    swing_params = SwingParams.from_dict(merged)
    assert_experiment_ready(swing_params)
    return swing_params, training_days


def default_output_dir(experiment_id: str, manifest: dict[str, Any] | None = None) -> Path:
    return output_root(manifest) / experiment_id


def train_experiment(
    experiment_id: str,
    candles,
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
    regime_path: Any = _USE_MANIFEST_REGIME,
    manifest: dict[str, Any] | None = None,
    swing_params: SwingParams | None = None,
    training_days: int | None = None,
):
    """Fit one version and attach ``experiment_id`` to the report."""

    base = swing_params or SwingParams()
    params, preset_days = swing_params_for_experiment(
        experiment_id,
        base=base,
        manifest=manifest,
        regime_path=regime_path,
    )
    days = training_days if training_days is not None else preset_days
    window = candles
    if days is not None:
        window = recent_candles(candles, days)
    classifier = train_swing_classifier(
        window,
        swing_params=params,
        symbol=symbol,
        timeframe=timeframe,
        training_days=days,
    )
    classifier.report["experiment"] = {
        "id": experiment_id,
        "title": experiment_spec(experiment_id, manifest).get("title", ""),
        "manifest": str(manifest_path()),
        "swing_params": params.to_dict(),
    }
    lineage = lineage_manifest_for_experiment(experiment_id)
    if lineage is not None:
        from ml.swing_classifier.research_gate import evaluate_research_gate

        classifier.report["lineage"] = {
            "id": experiment_id,
            **lineage_spec(experiment_id, lineage),
            "lineage_key": lineage.get("lineage"),
        }
        classifier.report["research_gate"] = evaluate_research_gate(classifier.report, lineage=lineage)
    return classifier


def load_evaluation_report(directory: str | Path) -> dict[str, Any]:
    path = Path(directory)
    json_path = path / "swing_report.json"
    if not json_path.is_file():
        raise SwingError(f"no swing_report.json under {path}")
    return json.loads(json_path.read_text(encoding="utf-8"))


def summarize_gate(report: dict[str, Any]) -> str:
    gate = report.get("gate") or {}
    lines = [
        f"experiment {report.get('experiment', {}).get('id', '?')}: "
        f"gate {'PASS' if gate.get('passed') else 'FAIL'}",
    ]
    for row in gate.get("scales") or []:
        lines.append(
            f"  {row['scale']}: log_loss={row['log_loss']:.4f} "
            f"baseline={row['baseline_log_loss']:.4f} skill={row['skill']:.4f}"
        )
    return "\n".join(lines)


def compare_reports(*directories: str | Path) -> str:
    rows: list[str] = []
    header = f"{'experiment':<10} {'scale':<14} {'skill':>8} {'log_loss':>10} {'bal_acc':>8} {'no_sw_recall':>12}"
    rows.append(header)
    rows.append("-" * len(header))
    horizon_header = (
        f"{'experiment':<10} {'scale':<14} {'horizon':>7} "
        f"{'event_loss':>11} {'event_skill':>11} {'prevalence':>10} {'pr_auc':>10}"
    )
    horizon_rows: list[str] = []
    for directory in directories:
        report = load_evaluation_report(directory)
        exp_id = str(report.get("experiment", {}).get("id", Path(directory).name))
        for scale in report.get("scales") or []:
            name = scale.get("name", "?")
            test = scale.get("test") or {}
            per_class = test.get("per_class") or {}
            no_swing = per_class.get("no_swing", {})
            recall = no_swing.get("recall")
            recall_s = f"{recall:.4f}" if recall is not None else "n/a"
            bal = test.get("balanced_accuracy")
            bal_s = f"{bal:.4f}" if bal is not None else "n/a"
            rows.append(
                f"{exp_id:<10} {name:<14} {test.get('skill', float('nan')):>8.4f} "
                f"{test.get('log_loss', float('nan')):>10.4f} {bal_s:>8} {recall_s:>12}"
            )
            mh = scale.get("multi_horizon") or {}
            for block in mh.get("horizon_metrics_calibrated") or mh.get("horizon_metrics") or []:
                horizon_rows.append(
                    f"{exp_id:<10} {name:<14} {int(block.get('horizon', 0)):>7} "
                    f"{block.get('log_loss', float('nan')):>11.4f} "
                    f"{block.get('skill', float('nan')):>11.4f} "
                    f"{block.get('event_prevalence', float('nan')):>10.4f} "
                    f"{block.get('pr_auc', block.get('no_sw_pr_auc', float('nan'))):>10.4f}"
                )
    body = "\n".join(rows)
    if horizon_rows:
        body += "\n\n" + horizon_header + "\n" + "-" * len(horizon_header) + "\n" + "\n".join(horizon_rows)
    return body


def list_experiments(manifest: dict[str, Any] | None = None) -> str:
    data = manifest or load_manifest()
    root = output_root(data)
    lines = [f"Manifest: {manifest_path()}", f"Output root: {root}", ""]
    for exp_id in experiment_ids(data):
        spec = experiment_spec(exp_id, data)
        days = spec.get("training_days")
        days_s = "full history" if days is None else f"{days}d"
        flags = []
        if spec.get("active_development"):
            flags.append("active")
        if spec.get("hierarchical"):
            flags.append("hier")
        if spec.get("swing_history_features"):
            flags.append("history")
        if spec.get("multi_scale_context"):
            flags.append("multi-scale")
        if spec.get("multi_horizon_event"):
            flags.append("multi-horizon")
        if spec.get("multi_horizon_calibration") and spec.get("multi_horizon_calibration") != "monotonic":
            flags.append(f"mh-cal={spec.get('multi_horizon_calibration')}")
        if spec.get("multi_horizon_diagnostics"):
            flags.append("mh-diags")
        if spec.get("event_head_class_weight") is False:
            flags.append("unweighted-event")
        if spec.get("multi_horizon_integration_report"):
            flags.append("mh-integrate")
        if spec.get("hierarchical_variant") == "D":
            flags.append("staged")
        if spec.get("horizon_grid_scale") not in (None, 1.0, 1):
            flags.append(f"h-grid×{spec.get('horizon_grid_scale')}")
        if spec.get("staged_head_calibration") not in (None, "none"):
            flags.append(f"staged-cal={spec.get('staged_head_calibration')}")
        if spec.get("regime_path") is None:
            flags.append("no-regime")
        flag_s = ", ".join(flags) if flags else "baseline structure only"
        lines.append(f"  {exp_id}  [{days_s}; {flag_s}]  {spec.get('title', '')}")
    return "\n".join(lines)


def _train_cli(args: argparse.Namespace) -> None:
    from feature_store import FeatureStore

    experiment_id = args.experiment or os.environ.get("SWING_CLASSIFIER_EXPERIMENT")
    if not experiment_id:
        raise SwingError("set --experiment or SWING_CLASSIFIER_EXPERIMENT")

    store = FeatureStore(args.root)
    candles = store.read(args.exchange, args.market, args.symbol, args.timeframe)
    if candles.empty:
        raise SwingError(f"no candles stored for {args.symbol} {args.timeframe}")

    train_kwargs: dict[str, Any] = {
        "symbol": args.symbol,
        "timeframe": args.timeframe,
        "training_days": args.days,
    }
    if args.regime is not None:
        train_kwargs["regime_path"] = args.regime
    classifier = train_experiment(experiment_id, candles, **train_kwargs)
    out = Path(args.output) if args.output else default_output_dir(experiment_id)
    path = classifier.save(out)
    print(summarize_gate(classifier.report))
    if classifier.report.get("research_gate"):
        from ml.swing_classifier.research_gate import summarize_research_gate

        print(summarize_research_gate(classifier.report["research_gate"]))
    print(f"saved {path}")


def _batch_train_cli(args: argparse.Namespace) -> None:
    from feature_store import FeatureStore

    if args.lineage in _LINEAGE_MANIFESTS:
        ids = lineage_experiment_ids(lineage_key=args.lineage)
    elif args.experiments:
        ids = tuple(args.experiments)
    else:
        ids = ()
    if not ids:
        raise SwingError("no experiments selected for batch train")

    store = FeatureStore(args.root)
    candles = store.read(args.exchange, args.market, args.symbol, args.timeframe)
    if candles.empty:
        raise SwingError(f"no candles stored for {args.symbol} {args.timeframe}")

    for experiment_id in ids:
        if args.skip_existing:
            out = Path(args.output) if args.output else default_output_dir(experiment_id)
            if (out / "swing_report.json").is_file():
                print(f"skip {experiment_id} (existing report at {out})")
                continue
        train_kwargs: dict[str, Any] = {
            "symbol": args.symbol,
            "timeframe": args.timeframe,
            "training_days": args.days,
        }
        if args.regime is not None:
            train_kwargs["regime_path"] = args.regime
        classifier = train_experiment(experiment_id, candles, **train_kwargs)
        out = Path(args.output) if args.output else default_output_dir(experiment_id)
        path = classifier.save(out)
        print(f"{experiment_id}: saved {path} | skill gate {'PASS' if classifier.report['gate']['passed'] else 'FAIL'}")


def _research_gate_cli(args: argparse.Namespace) -> None:
    from ml.swing_classifier.research_gate import (
        evaluate_research_gate,
        evaluate_walk_forward_research_gate,
        summarize_research_gate,
    )

    path = Path(args.directory)
    if path.name.endswith(".json") or (path.is_file() and path.suffix == ".json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "candidates" in payload:
            result = evaluate_walk_forward_research_gate(payload)
        else:
            result = evaluate_research_gate(payload)
    else:
        report = load_evaluation_report(path)
        result = evaluate_research_gate(report)
    print(summarize_research_gate(result))


def _compare_lineage_cli(args: argparse.Namespace) -> None:
    root = output_root()
    lineage_key = getattr(args, "lineage", "1.2.0")
    directories = [root / exp_id for exp_id in lineage_experiment_ids(lineage_key=lineage_key)]
    missing = [path for path in directories if not (path / "swing_report.json").is_file()]
    if missing and not args.allow_missing:
        names = ", ".join(path.name for path in missing)
        raise SwingError(f"missing saved runs for: {names} (train first or pass --allow-missing)")
    present = [path for path in directories if (path / "swing_report.json").is_file()]
    print(compare_reports(*present))


def _show_cli(args: argparse.Namespace) -> None:
    report = load_evaluation_report(args.directory)
    if args.markdown:
        print(render_report(report))
    else:
        print(summarize_gate(report))
        if report.get("research_gate"):
            from ml.swing_classifier.research_gate import summarize_research_gate

            print(summarize_research_gate(report["research_gate"]))
        series = report.get("series") or {}
        print(
            f"bars={series.get('rows')} "
            f"{series.get('first_open_time_utc')} .. {series.get('last_open_time_utc')}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Swing classifier experiment runner")
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser("list", help="List roadmap experiment ids and flags")
    list_parser.set_defaults(command="list")

    train_parser = sub.add_parser("train", help="Train one experiment version")
    train_parser.add_argument("experiment", nargs="?", default=None, help="Roadmap id, e.g. 1.1.2")
    train_parser.add_argument("--exchange", default="binance")
    train_parser.add_argument("--market", default="usdm")
    train_parser.add_argument("--symbol", default="BTCUSDT")
    train_parser.add_argument("--timeframe", default="15m")
    train_parser.add_argument("--root", default=None)
    train_parser.add_argument(
        "--regime",
        default=None,
        help="Override regime detector path from the experiment manifest (omit to use manifest defaults)",
    )
    train_parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Override training-day window from the manifest",
    )
    train_parser.add_argument("--output", default=None, help="Override output directory")
    train_parser.set_defaults(command="train")

    show_parser = sub.add_parser("show", help="Print evaluation summary from a saved run")
    show_parser.add_argument("directory", help="Experiment output directory")
    show_parser.add_argument("--markdown", action="store_true", help="Print full swing_report.md")
    show_parser.set_defaults(command="show")

    compare_parser = sub.add_parser("compare", help="Compare test metrics across saved runs")
    compare_parser.add_argument("directories", nargs="+", help="Experiment output directories")
    compare_parser.set_defaults(command="compare")

    batch_parser = sub.add_parser("batch-train", help="Train each experiment in a roadmap lineage")
    batch_parser.add_argument(
        "--lineage",
        default="1.2.0",
        help="Lineage key: 1.2.0 (A…G) or 1.3.0-B (B0…B4)",
    )
    batch_parser.add_argument("--experiments", nargs="*", default=None, help="Optional explicit experiment ids")
    batch_parser.add_argument("--skip-existing", action="store_true", help="Skip ids with swing_report.json")
    batch_parser.add_argument("--exchange", default="binance")
    batch_parser.add_argument("--market", default="usdm")
    batch_parser.add_argument("--symbol", default="BTCUSDT")
    batch_parser.add_argument("--timeframe", default="15m")
    batch_parser.add_argument("--root", default=None)
    batch_parser.add_argument("--regime", default=None)
    batch_parser.add_argument("--days", type=int, default=None)
    batch_parser.add_argument("--output", default=None)
    batch_parser.set_defaults(command="batch-train")

    gate_parser = sub.add_parser("research-gate", help="Evaluate a saved run against 1.2.0 research targets")
    gate_parser.add_argument("directory", help="Experiment output directory")
    gate_parser.set_defaults(command="research-gate")

    lineage_compare = sub.add_parser("compare-lineage", help="Compare saved runs for a roadmap lineage")
    lineage_compare.add_argument("--lineage", default="1.2.0", help="Lineage key: 1.2.0 or 1.3.0-B")
    lineage_compare.add_argument("--allow-missing", action="store_true")
    lineage_compare.set_defaults(command="compare-lineage")

    correctness_list = sub.add_parser("correctness-list", help="List 1.3.0-A correctness experiment ids")
    correctness_list.set_defaults(command="correctness-list")

    correctness_run = sub.add_parser("correctness-run", help="Run one 1.3.0-A correctness experiment")
    correctness_run.add_argument("experiment", help="Correctness id, e.g. 1.3.0-A0")
    correctness_run.set_defaults(command="correctness-run")

    correctness_gate = sub.add_parser(
        "correctness-gate",
        help="Run the full 1.3.0-A acceptance gate (blocks optimization until all pass)",
    )
    correctness_gate.add_argument("--no-write", action="store_true", help="Skip writing correctness_report.json")
    correctness_gate.set_defaults(command="correctness-gate")

    args = parser.parse_args(argv)
    if args.command == "list":
        print(list_experiments())
    elif args.command == "train":
        _train_cli(args)
    elif args.command == "show":
        _show_cli(args)
    elif args.command == "compare":
        print(compare_reports(*args.directories))
    elif args.command == "batch-train":
        _batch_train_cli(args)
    elif args.command == "research-gate":
        _research_gate_cli(args)
    elif args.command == "compare-lineage":
        _compare_lineage_cli(args)
    elif args.command == "correctness-list":
        from ml.swing_classifier.correctness.manifest import load_correctness_manifest

        data = load_correctness_manifest(_CORRECTNESS_MANIFEST)
        for exp_id in data.get("experiment_ids") or []:
            spec = (data.get("experiments") or {}).get(exp_id, {})
            print(f"  {exp_id}  {spec.get('task', '')}")
    elif args.command == "correctness-run":
        from ml.swing_classifier.correctness.gate import run_correctness_experiment, summarize_gate

        result = run_correctness_experiment(args.experiment)
        print(summarize_gate({"passed": result.get("passed"), "experiments": [result]}))
        if not result.get("passed"):
            raise SystemExit(1)
    elif args.command == "correctness-gate":
        from ml.swing_classifier.correctness.gate import run_acceptance_gate, summarize_gate

        report = run_acceptance_gate(write_report=not args.no_write)
        print(summarize_gate(report))
        if not report.get("passed"):
            raise SystemExit(1)


if __name__ == "__main__":
    main()