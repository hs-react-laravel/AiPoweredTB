"""Checks that future structure stays in the labels.

A label may use swings that confirm after the decision bar. A feature at
that bar must not. The audit walks the swing list on its own and compares
the label frame with that walk: unconfirmed pivots stay flagged until their
confirmation, missing future swings stay empty, and a censored row keeps a
horizon through the last candle.

Overlapping windows are purged by that horizon. A training bar is removed
when its label end reaches the test interval. Prefix replay checks a
feature function the other way: the row at the end of a prefix has to match
the same row computed on the full series.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from labels.errors import LabelError, finite_or_nan, require_int
from labels.excursion_labels import path_excursions
from labels.scenario_labels import LABEL_COLUMNS, SCENARIOS
from labels.swing_labels import prepare
from structure.classifier import swing_relation
from structure.swing_geometry import Swing, visible_swings

TARGET_NUMBERS = (
    "next_swing_price",
    "next_swing_magnitude_atr",
    "next_swing_duration",
    "second_swing_magnitude_atr",
    "second_swing_duration",
    "third_swing_magnitude_atr",
    "third_swing_duration",
    "maximum_favorable_excursion",
    "maximum_adverse_excursion",
)
_FAILURE_LIMIT = 8


@dataclass(frozen=True)
class LeakageReport:
    """Result of one audit pass."""

    ok: bool
    failures: tuple[str, ...]


def audit_labels(
    candles: pd.DataFrame,
    atr: np.ndarray,
    swings: tuple[Swing, ...] | list[Swing],
    labels: pd.DataFrame,
) -> LeakageReport:
    """Compare ``labels`` with the swings that confirm after each bar."""

    prepared = prepare(candles, swings, atr)
    if not isinstance(labels, pd.DataFrame):
        return _report(["labels must be a dataframe"])
    if len(labels) != len(prepared.frame):
        return _report(["label rows must match the candles"])
    missing = [name for name in LABEL_COLUMNS if name not in labels.columns]
    if missing:
        return _report(["labels are missing " + ", ".join(missing)])

    ordered = prepared.ordered
    high = prepared.frame["high"].to_numpy(dtype=np.float64)
    low = prepared.frame["low"].to_numpy(dtype=np.float64)
    close = prepared.frame["close"].to_numpy(dtype=np.float64)
    available = prepared.frame["available_at_ms"].to_numpy(dtype=np.int64)
    count = len(prepared.frame)
    failures: list[str] = []
    for index in range(count):
        upcoming = [position for position, swing in enumerate(ordered) if swing.confirm_index > index][:3]
        row = labels.iloc[index]
        _expect_window(failures, index, count, ordered, upcoming, row, available)
        _expect_levels(failures, index, ordered, upcoming, row, float(prepared.atr[index]), high, low, close)
        if len(failures) >= _FAILURE_LIMIT:
            break
    return _report(failures)


def audit_feature_causality(
    features: pd.DataFrame,
    replay,
    columns: tuple[str, ...] | list[str] | None = None,
) -> LeakageReport:
    """The last row of each prefix replay must match the full feature row.

    ``replay(end)`` returns the feature frame of candles ``0`` through
    ``end`` inclusive. A value that appears only when later candles are
    included is a leak.
    """

    if not isinstance(features, pd.DataFrame):
        raise LabelError("features must be a dataframe")
    names = tuple(features.columns if columns is None else columns)
    failures: list[str] = []
    for end in range(len(features)):
        prefix = replay(end)
        if not isinstance(prefix, pd.DataFrame) or len(prefix) != end + 1:
            failures.append(f"bar {end} replay did not return one row per closed candle")
            continue
        current = prefix.iloc[-1]
        full = features.iloc[end]
        for name in names:
            if name not in prefix.columns:
                failures.append(f"bar {end} replay is missing {name}")
                continue
            if not _same(current[name], full[name]):
                failures.append(f"bar {end} column {name} changes when later candles are added")
        if len(failures) >= _FAILURE_LIMIT:
            break
    return _report(failures)


def audit_feature_isolation(features: pd.DataFrame, labels: pd.DataFrame) -> LeakageReport:
    """Feature columns must not be copies of the training targets."""

    if not isinstance(features, pd.DataFrame) or not isinstance(labels, pd.DataFrame):
        raise LabelError("features and labels must be dataframes")
    failures: list[str] = []
    shared = [name for name in features.columns if name in labels.columns]
    if shared:
        failures.append("feature columns repeat label names: " + ", ".join(shared))
    for name in features.columns:
        values = features[name].to_numpy()
        if values.dtype == object or not np.issubdtype(np.asarray(values).dtype, np.number):
            continue
        for target in TARGET_NUMBERS:
            if target not in labels.columns:
                continue
            if _copies(values, labels[target].to_numpy()):
                failures.append(f"feature {name} copies {target}")
                break
    return _report(failures)


def purge_label_windows(
    train_index: np.ndarray,
    labels: pd.DataFrame,
    test_start: int,
    test_end: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop training bars whose label window reaches ``[test_start, test_end)``.

    The horizon is the per-bar distance to ``label_end``. Rows overlap, so
    the purge follows each row instead of one fixed horizon.
    """

    if not isinstance(labels, pd.DataFrame) or "horizon" not in labels.columns:
        raise LabelError("labels must carry a horizon column")
    train = _index_array(train_index, "train_index")
    start = require_int("test_start", test_start, minimum=0)
    end = require_int("test_end", test_end, minimum=0)
    if start >= end:
        raise LabelError("test_end must be greater than test_start")
    horizons = np.asarray(labels["horizon"])
    if horizons.ndim != 1:
        raise LabelError("horizon must be one value per candle")
    if train.size and int(train.max()) >= horizons.size:
        raise LabelError("a training bar is outside the label frame")
    try:
        distances = np.array(horizons, dtype=np.int64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise LabelError("horizon must be whole bars") from exc
    if np.any(distances < 0):
        raise LabelError("horizon must be a non-negative number of bars")
    reaches = train + distances[train]
    overlaps = (train < end) & (reaches >= start)
    return train[~overlaps].copy(), train[overlaps].copy()


def assert_no_leakage(report: LeakageReport) -> None:
    """Raise when an audit report contains failures."""

    if not report.ok:
        raise LabelError("; ".join(report.failures))


def _expect_window(failures, index, count, ordered, upcoming, row, available) -> None:
    censored = len(upcoming) < 3
    label_end = count - 1 if censored else ordered[upcoming[-1]].confirm_index
    if int(row["swings_ahead"]) != len(upcoming):
        failures.append(f"bar {index} swings_ahead does not match the future confirmations")
    if bool(row["censored"]) != censored:
        failures.append(f"bar {index} censorship does not match the missing future swings")
    if bool(row["no_swing"]) != (len(upcoming) == 0):
        failures.append(f"bar {index} no-swing flag does not match the future confirmations")
    if int(row["label_end"]) != label_end or int(row["horizon"]) != label_end - index:
        failures.append(f"bar {index} label window does not end on the third confirmation or the series end")
    if label_end < index or label_end >= count:
        failures.append(f"bar {index} label end leaves the series")
    pending = bool(upcoming) and ordered[upcoming[0]].pivot_index <= index
    if bool(row["next_pivot_unconfirmed"]) != pending:
        failures.append(f"bar {index} unconfirmed-pivot flag does not match the next swing")
    if len(upcoming) == 0:
        if row["next_swing_direction"] != "" or row["next_swing_type"] != "":
            failures.append(f"bar {index} names a swing that never confirms")
        if row["scenario"] != "no_swing" or row["swing_sequence"] != "" or bool(row["sequence_complete"]):
            failures.append(f"bar {index} no-swing row still carries a path")
        return
    swing = ordered[upcoming[0]]
    if swing.confirm_index <= index:
        failures.append(f"bar {index} uses a swing that was already confirmed")
    if swing in visible_swings(ordered, int(available[index])):
        failures.append(f"bar {index} labels a swing that was already visible")
    if censored and row["scenario"] not in ("censored", "bullish_reversal", "bearish_reversal"):
        failures.append(f"bar {index} censored path has scenario {row['scenario']}")
    if not censored and row["scenario"] in ("censored", "no_swing"):
        failures.append(f"bar {index} complete path is marked {row['scenario']}")
    if row["scenario"] not in SCENARIOS:
        failures.append(f"bar {index} scenario {row['scenario']} is not a structure outcome")


def _expect_levels(failures, index, ordered, upcoming, row, atr, high, low, close) -> None:
    ranks = (
        ("next_swing_type", "next_swing_magnitude_atr", "next_swing_duration", True),
        ("second_swing_type", "second_swing_magnitude_atr", "second_swing_duration", False),
        ("third_swing_type", "third_swing_magnitude_atr", "third_swing_duration", False),
    )
    types: list[str] = []
    for rank, (type_name, magnitude_name, duration_name, is_next) in enumerate(ranks):
        if rank >= len(upcoming):
            types_ok = row[type_name] == ""
            numbers_ok = math.isnan(finite_or_nan(row[magnitude_name])) and math.isnan(finite_or_nan(row[duration_name]))
            price_ok = True if not is_next else math.isnan(finite_or_nan(row["next_swing_price"]))
            direction_ok = True if not is_next else row["next_swing_direction"] == ""
            if not (types_ok and numbers_ok and price_ok and direction_ok):
                failures.append(f"bar {index} fills a swing rank the series does not confirm")
            continue
        position = upcoming[rank]
        swing = ordered[position]
        relation = _relation(ordered, position)
        types.append(relation)
        if row[type_name] != relation:
            failures.append(f"bar {index} {type_name} does not match the confirmed pivot")
        span = None if position == 0 else (swing.pivot_price - ordered[position - 1].pivot_price, swing.pivot_index - ordered[position - 1].pivot_index)
        if span is None or not math.isfinite(atr) or atr <= 0:
            magnitude = math.nan
            duration = math.nan if span is None else float(span[1])
        else:
            magnitude = span[0] / atr
            duration = float(span[1])
        if not _close(row[magnitude_name], magnitude) or not _close(row[duration_name], duration):
            failures.append(f"bar {index} {magnitude_name} does not match the leg in decision ATR")
        if is_next:
            if row["next_swing_direction"] != swing.direction or not _close(row["next_swing_price"], swing.pivot_price):
                failures.append(f"bar {index} next swing price or direction does not match the confirmation")
    sequence = "-".join(types)
    complete = len(types) == 3 and all(types)
    if row["swing_sequence"] != sequence or bool(row["sequence_complete"]) != complete:
        failures.append(f"bar {index} sequence does not follow the three future types")
    if len(upcoming) == 0:
        if not (_missing(row["maximum_favorable_excursion"]) and _missing(row["maximum_adverse_excursion"])):
            failures.append(f"bar {index} records an excursion without a future swing")
        return
    end = ordered[upcoming[-1]].confirm_index
    direction = ordered[upcoming[0]].direction
    favorable, adverse = path_excursions(high, low, close, atr, index, end, direction)
    if not _close(row["maximum_favorable_excursion"], favorable) or not _close(row["maximum_adverse_excursion"], adverse):
        failures.append(f"bar {index} excursion does not stop on the last labeled confirmation")


def _relation(ordered: tuple[Swing, ...], position: int) -> str:
    swing = ordered[position]
    previous = None
    for earlier in ordered[:position]:
        if earlier.direction == swing.direction:
            previous = earlier.pivot_price
    return swing_relation(swing.direction, swing.pivot_price, previous)


def _report(failures: list[str]) -> LeakageReport:
    if len(failures) > _FAILURE_LIMIT:
        hidden = len(failures) - _FAILURE_LIMIT
        failures = failures[:_FAILURE_LIMIT] + [f"{hidden} more mismatches"]
    return LeakageReport(ok=not failures, failures=tuple(failures))


def _index_array(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype == np.bool_:
        raise LabelError(f"{name} must be one series of bar indices")
    if np.issubdtype(array.dtype, np.floating):
        if array.size and (not np.isfinite(array).all() or np.any(array != np.floor(array))):
            raise LabelError(f"{name} must be whole bar indices")
    try:
        index = np.array(array, dtype=np.int64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise LabelError(f"{name} must be one series of bar indices") from exc
    if np.any(index < 0):
        raise LabelError(f"{name} must be non-negative bar indices")
    return index


def _copies(feature: np.ndarray, target: np.ndarray) -> bool:
    try:
        left = np.asarray(feature, dtype=np.float64)
        right = np.asarray(target, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    if left.shape != right.shape:
        return False
    mask = np.isfinite(left) & np.isfinite(right)
    if int(mask.sum()) < 3:
        return False
    return bool(np.allclose(left[mask], right[mask], rtol=1e-8, atol=1e-8))


def _missing(value: object) -> bool:
    return math.isnan(finite_or_nan(value))


def _close(actual: object, expected: float) -> bool:
    left = finite_or_nan(actual)
    if math.isnan(expected):
        return math.isnan(left)
    return math.isfinite(left) and math.isclose(left, expected, rel_tol=1e-9, abs_tol=1e-9)


def _same(left: object, right: object) -> bool:
    if _is_missing(left) and _is_missing(right):
        return True
    if isinstance(left, (bool, np.bool_)) or isinstance(right, (bool, np.bool_)):
        return bool(left) == bool(right)
    if isinstance(left, str) or isinstance(right, str):
        return left == right
    try:
        return _close(left, float(right))
    except (TypeError, ValueError, LabelError):
        return left == right


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False
