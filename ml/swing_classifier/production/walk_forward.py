"""Expanding-window walk-forward validation schedule and fold runner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from data.availability import format_utc

MS_PER_DAY = 24 * 60 * 60 * 1000


@dataclass(frozen=True)
class WalkForwardFold:
    index: int
    train_start_ms: int
    train_end_ms: int
    cal_start_ms: int
    cal_end_ms: int
    test_start_ms: int
    test_end_ms: int


def iter_folds(
    candles: pd.DataFrame,
    *,
    train_days: int,
    calibration_days: int,
    test_days: int,
    step_days: int,
    min_folds: int = 4,
) -> list[WalkForwardFold]:
    """Build non-overlapping evaluation folds on ``open_time_ms``."""

    frame = candles.sort_values("open_time_ms").reset_index(drop=True)
    if frame.empty:
        return []
    times = frame["open_time_ms"].to_numpy(dtype=np.int64)
    start = int(times[0])
    end = int(times[-1])
    train_ms = train_days * MS_PER_DAY
    cal_ms = calibration_days * MS_PER_DAY
    test_ms = test_days * MS_PER_DAY
    step_ms = step_days * MS_PER_DAY

    folds: list[WalkForwardFold] = []
    index = 0
    train_start = start
    while True:
        train_end = train_start + train_ms
        cal_end = train_end + cal_ms
        test_end = cal_end + test_ms
        if test_end > end:
            break
        folds.append(
            WalkForwardFold(
                index=index,
                train_start_ms=train_start,
                train_end_ms=train_end,
                cal_start_ms=train_end,
                cal_end_ms=cal_end,
                test_start_ms=cal_end,
                test_end_ms=test_end,
            )
        )
        index += 1
        train_start += step_ms
    if len(folds) < min_folds:
        return folds
    return folds


def fold_windows_to_dict(folds: list[WalkForwardFold]) -> list[dict[str, Any]]:
    return [
        {
            "index": fold.index,
            "train": {
                "start_utc": format_utc(fold.train_start_ms),
                "end_utc": format_utc(fold.train_end_ms),
            },
            "calibration": {
                "start_utc": format_utc(fold.cal_start_ms),
                "end_utc": format_utc(fold.cal_end_ms),
            },
            "test": {
                "start_utc": format_utc(fold.test_start_ms),
                "end_utc": format_utc(fold.test_end_ms),
            },
        }
        for fold in folds
    ]


def slice_candles(candles: pd.DataFrame, start_ms: int, end_ms: int) -> pd.DataFrame:
    frame = candles.sort_values("open_time_ms").reset_index(drop=True)
    mask = (frame["open_time_ms"] >= start_ms) & (frame["open_time_ms"] < end_ms)
    return frame.loc[mask].reset_index(drop=True)


def run_walk_forward_schedule(
    candles: pd.DataFrame,
    *,
    train_days: int = 720,
    calibration_days: int = 90,
    test_days: int = 90,
    step_days: int = 90,
    min_folds: int = 4,
) -> dict[str, Any]:
    """Return fold boundaries only (training per fold is invoked separately)."""

    folds = iter_folds(
        candles,
        train_days=train_days,
        calibration_days=calibration_days,
        test_days=test_days,
        step_days=step_days,
        min_folds=min_folds,
    )
    return {
        "fold_count": len(folds),
        "train_days": train_days,
        "calibration_days": calibration_days,
        "test_days": test_days,
        "step_days": step_days,
        "folds": fold_windows_to_dict(folds),
    }


def main(argv: list[str] | None = None) -> None:
    import argparse

    from feature_store import FeatureStore

    from ml.swing_classifier.production.config import load_release_spec

    parser = argparse.ArgumentParser(description="Walk-forward fold schedule for swing classifier")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)
    parser.add_argument("--output", default="models/swing_classifier/releases/1.2.0/walk_forward_report.json")
    parser.add_argument("--spec", default=None)
    args = parser.parse_args(argv)

    spec = load_release_spec(Path(args.spec)) if args.spec else load_release_spec()
    wf = spec.get("walk_forward") or {}
    store = FeatureStore(args.root)
    candles = store.read("binance", "usdm", args.symbol, args.timeframe)
    report = run_walk_forward_schedule(
        candles,
        train_days=int(wf.get("train_days", 720)),
        calibration_days=int(wf.get("calibration_days", 90)),
        test_days=int(wf.get("test_days", 90)),
        step_days=int(wf.get("step_days", 90)),
        min_folds=int(wf.get("min_folds", 4)),
    )
    report["symbol"] = args.symbol
    report["timeframe"] = args.timeframe
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({report['fold_count']} folds)")


if __name__ == "__main__":
    main()