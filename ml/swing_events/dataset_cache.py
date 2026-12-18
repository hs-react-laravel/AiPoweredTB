"""Disk cache for shared swing-event datasets (one parquet per scale)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from features.indicators import atr
from features.spec import spec_version
from structure.multi_scale import detect_scales
from structure.structure_cache import fingerprint as candles_fingerprint

CACHE_VERSION = "1.0.0"
DEFAULT_CACHE_ROOT = Path("data/cache/swing_events")
DEFAULT_EXCHANGE = "binance"
DEFAULT_MARKET = "usdm"
DEFAULT_SYMBOL = "BTCUSDT"
DEFAULT_TIMEFRAME = "15m"
SeriesRef = dict[str, str]
LABEL_DEFINITIONS = {
    "structure_forecast": "event_sampling_v1",
    "classifier": "assign_event_labels_v1",
    "duration": "attach_duration_targets_v1",
    "magnitude": "structure_targets_v1",
}


def cache_root(path: Path | str | None = None) -> Path:
    return Path(path) if path is not None else DEFAULT_CACHE_ROOT


def resolve_cache_dir(
    cache_dir: Path | str | None,
    series: SeriesRef | None,
) -> Path:
    """Partition cache files by feature-store series when known."""

    base = cache_root(cache_dir)
    if not series:
        return base
    return (
        base
        / series["exchange"]
        / series["market"]
        / series["symbol"]
        / series["timeframe"]
    )


def series_from_store(
    exchange: str,
    market: str,
    symbol: str,
    timeframe: str,
    *,
    root: Path | str | None = None,
) -> SeriesRef:
    from feature_store import FeatureStore

    store = FeatureStore(root)
    return {
        "exchange": exchange,
        "market": market,
        "symbol": symbol,
        "timeframe": timeframe,
        "store_root": str(store.root.resolve()),
    }


def read_store_candles(
    exchange: str = DEFAULT_EXCHANGE,
    market: str = DEFAULT_MARKET,
    symbol: str = DEFAULT_SYMBOL,
    timeframe: str = DEFAULT_TIMEFRAME,
    *,
    root: Path | str | None = None,
) -> tuple[pd.DataFrame, SeriesRef]:
    from feature_store import FeatureStore

    store = FeatureStore(root)
    candles = store.read(exchange, market, symbol, timeframe)
    if candles.empty:
        raise ValueError(
            f"No candles under {store.root / exchange / market / symbol / f'{timeframe}.parquet'}"
        )
    series = series_from_store(exchange, market, symbol, timeframe, root=store.root)
    return candles.sort_values("open_time_ms").reset_index(drop=True), series


def _horizons(classifier: object) -> dict[str, int]:
    horizons = getattr(classifier, "horizons", None)
    if not horizons:
        raise ValueError("classifier horizons are required to build the swing-events cache")
    return {str(name): int(value) for name, value in dict(horizons).items()}


def build_fingerprint(
    candles: pd.DataFrame,
    classifier: object,
    *,
    min_completed_legs: int,
    series: SeriesRef | None = None,
) -> dict[str, Any]:
    swing_params = getattr(classifier, "swing_params", None)
    feature_params = getattr(classifier, "feature_params", None)
    if feature_params is None:
        raise ValueError("classifier feature_params are required")
    fingerprint = {
        "cache_version": CACHE_VERSION,
        "candles": candles_fingerprint(candles),
        "feature_spec_version": spec_version(feature_params),
        "feature_params": asdict(feature_params),
        "swing_params": swing_params.to_dict() if swing_params is not None else {},
        "horizons": _horizons(classifier),
        "duration_min_completed_legs": int(min_completed_legs),
        "label_definitions": dict(LABEL_DEFINITIONS),
    }
    if series is not None:
        fingerprint["series"] = dict(series)
    return fingerprint


def _fingerprint_digest(fingerprint: dict[str, Any]) -> str:
    payload = json.dumps(fingerprint, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def manifest_path(root: Path) -> Path:
    return root / "manifest.json"


def _scale_path(root: Path, scale: str) -> Path:
    return root / f"{scale}.parquet"


def load_cached_datasets(
    candles: pd.DataFrame,
    classifier: object,
    *,
    cache_dir: Path | str | None = None,
    min_completed_legs: int = 5,
    series: SeriesRef | None = None,
) -> dict[str, pd.DataFrame] | None:
    """Return cached frames when the manifest fingerprint matches."""

    root = resolve_cache_dir(cache_dir, series)
    path = manifest_path(root)
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if manifest.get("cache_version") != CACHE_VERSION:
        return None
    expected = build_fingerprint(
        candles,
        classifier,
        min_completed_legs=min_completed_legs,
        series=series,
    )
    if manifest.get("fingerprint") != expected:
        return None
    scales = manifest.get("scales")
    files = manifest.get("files")
    if not isinstance(scales, list) or not isinstance(files, dict):
        return None
    datasets: dict[str, pd.DataFrame] = {}
    for scale in scales:
        name = str(scale)
        relative = files.get(name)
        if not relative:
            return None
        parquet_path = root / str(relative)
        if not parquet_path.is_file():
            return None
        datasets[name] = pd.read_parquet(parquet_path)
    return datasets


def build_swing_event_datasets(
    candles: pd.DataFrame,
    classifier: object,
    *,
    min_completed_legs: int = 5,
) -> dict[str, pd.DataFrame]:
    """Compute structure, classifier, magnitude, and duration columns once."""

    from features.pipeline import FeaturePipeline
    from ml.structure_forecast.dataset import prepare_dataset
    from ml.swing_classifier.features import regime_matrix
    from ml.swing_classifier.train import (
        _atr,
        _ordered_candles,
        assign_event_labels,
        attach_scale,
    )
    from ml.swing_duration.dataset import attach_duration_targets
    from ml.swing_duration.features import attach_duration_features

    horizons = _horizons(classifier)
    ordered = _ordered_candles(candles)
    pipeline = FeaturePipeline(classifier.feature_params).generate(ordered)
    ranges = _atr(ordered)
    regime = regime_matrix(ordered, getattr(classifier.swing_params, "regime_path", None))

    base = prepare_dataset(ordered, classifier)
    structures = {
        result.name: result.swings
        for result in detect_scales(ordered, ranges)
    }

    datasets: dict[str, pd.DataFrame] = {}
    for scale, frame in base.items():
        horizon = horizons[scale]
        _, clock = attach_scale(pipeline, ordered, ranges, scale, regime_probs=regime)
        label, classifier_label_end = assign_event_labels(
            clock.next_type,
            clock.next_confirm,
            horizon,
            len(frame),
        )
        enriched = frame.copy()
        enriched["swing_label"] = label
        enriched["classifier_label_end"] = classifier_label_end
        enriched = attach_duration_targets(enriched, horizon)
        enriched = attach_duration_features(
            enriched,
            swings=structures[scale],
            min_completed_legs=min_completed_legs,
        )
        datasets[scale] = enriched
    return datasets


def save_cached_datasets(
    datasets: dict[str, pd.DataFrame],
    candles: pd.DataFrame,
    classifier: object,
    *,
    cache_dir: Path | str | None = None,
    min_completed_legs: int = 5,
    series: SeriesRef | None = None,
) -> Path:
    """Write ``manifest.json`` and one parquet per scale."""

    root = resolve_cache_dir(cache_dir, series)
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = build_fingerprint(
        candles,
        classifier,
        min_completed_legs=min_completed_legs,
        series=series,
    )
    files = {scale: f"{scale}.parquet" for scale in datasets}
    manifest = {
        "cache_version": CACHE_VERSION,
        "fingerprint": fingerprint,
        "fingerprint_sha256": _fingerprint_digest(fingerprint),
        "scales": list(datasets.keys()),
        "files": files,
        "row_counts": {scale: int(len(frame)) for scale, frame in datasets.items()},
    }
    for scale, frame in datasets.items():
        temporary = root / f"{scale}.parquet.tmp"
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, _scale_path(root, scale))
    temporary_manifest = manifest_path(root).with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_manifest, manifest_path(root))
    return root


def load_or_build_datasets(
    candles: pd.DataFrame,
    classifier: object,
    *,
    cache_dir: Path | str | None = None,
    min_completed_legs: int = 5,
    force: bool = False,
    series: SeriesRef | None = None,
) -> dict[str, pd.DataFrame]:
    if not force:
        cached = load_cached_datasets(
            candles,
            classifier,
            cache_dir=cache_dir,
            min_completed_legs=min_completed_legs,
            series=series,
        )
        if cached is not None:
            return cached
    datasets = build_swing_event_datasets(
        candles,
        classifier,
        min_completed_legs=min_completed_legs,
    )
    save_cached_datasets(
        datasets,
        candles,
        classifier,
        cache_dir=cache_dir,
        min_completed_legs=min_completed_legs,
        series=series,
    )
    return datasets


def add_store_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--exchange", default=DEFAULT_EXCHANGE)
    parser.add_argument("--market", default=DEFAULT_MARKET)
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL)
    parser.add_argument("--timeframe", default=DEFAULT_TIMEFRAME)
    parser.add_argument(
        "--root",
        default=None,
        help="Feature store root (default: project datasets/)",
    )
    parser.add_argument(
        "--candles",
        default=None,
        help="Optional parquet/CSV instead of the feature store",
    )


def load_candles_from_args(args: argparse.Namespace) -> tuple[pd.DataFrame, SeriesRef | None]:
    if getattr(args, "candles", None):
        path = Path(args.candles)
        if path.suffix == ".parquet":
            frame = pd.read_parquet(path)
        else:
            frame = pd.read_csv(path)
        return frame.sort_values("open_time_ms").reset_index(drop=True), None
    return read_store_candles(
        args.exchange,
        args.market,
        args.symbol,
        args.timeframe,
        root=args.root,
    )


def main(argv: list[str] | None = None) -> None:
    from ml.swing_classifier.predict import SwingClassifier

    parser = argparse.ArgumentParser(
        description="Build swing-event dataset cache from the feature store.",
    )
    add_store_arguments(parser)
    parser.add_argument("--classifier", default="models/swing_classifier")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument("--min-completed-legs", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    candles, series = load_candles_from_args(args)

    classifier = SwingClassifier.load(args.classifier)
    datasets = load_or_build_datasets(
        candles,
        classifier,
        cache_dir=args.cache_dir,
        min_completed_legs=args.min_completed_legs,
        force=args.force,
        series=series,
    )
    root = resolve_cache_dir(args.cache_dir, series)
    print(f"cached {len(datasets)} scales under {root}")
    for scale, frame in datasets.items():
        print(f"  {scale}: {len(frame):,} rows")


if __name__ == "__main__":
    main()