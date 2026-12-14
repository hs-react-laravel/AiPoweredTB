"""Parquet store of closed candles, with point-in-time higher-timeframe joins.

Files live at ``{root}/{exchange}/{market}/{symbol}/{timeframe}.parquet``.
A read with ``as_of_ms`` returns only candles whose close is already known.
``align`` attaches coarser timeframes by that same close instant.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from data.availability import format_utc, interval_ms
from data.errors import DataError, DataIntegrityError, LookaheadError
from data.ingestion.base import FetchMeta
from data.ingestion.normalize import NormalizeResult, normalize_ohlcv
from data.schema import AVAILABILITY_RULE, CANDLE_DTYPES, INTERVAL_MS, empty_candles

_HIGHER_FIELDS = (
    "open_time_ms",
    "available_at_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "is_synthetic",
)


class FeatureStore:
    """Historical OHLCV for one venue, partitioned by symbol and timeframe."""

    def __init__(self, root: str | Path | None = None) -> None:
        default = Path(__file__).resolve().parent / "datasets"
        self.root = Path(root) if root is not None else default

    def candle_path(self, exchange: str, market: str, symbol: str, timeframe: str) -> Path:
        return self.root / exchange / market / symbol / f"{timeframe}.parquet"

    def metadata_path(self, exchange: str, market: str, symbol: str, timeframe: str) -> Path:
        return self.root / exchange / market / symbol / f"{timeframe}.metadata.json"

    def report_path(self, exchange: str, market: str, symbol: str) -> Path:
        return self.root / exchange / market / symbol / "quality_report.json"

    def exists(self, exchange: str, market: str, symbol: str, timeframe: str) -> bool:
        return self.candle_path(exchange, market, symbol, timeframe).is_file()

    def read(
        self,
        exchange: str,
        market: str,
        symbol: str,
        timeframe: str,
        *,
        start_ms: int | None = None,
        as_of_ms: int | None = None,
    ) -> pd.DataFrame:
        """Return stored candles. ``as_of_ms`` drops anything not yet closed."""

        path = self.candle_path(exchange, market, symbol, timeframe)
        if not path.is_file():
            return empty_candles()
        frame = pd.read_parquet(path)
        for column, dtype in CANDLE_DTYPES.items():
            if column in frame.columns and dtype != "string":
                frame[column] = frame[column].astype(dtype)
        if start_ms is not None:
            frame = frame.loc[frame["open_time_ms"] >= int(start_ms)]
        if as_of_ms is not None:
            frame = frame.loc[frame["available_at_ms"] <= int(as_of_ms)]
        return frame.reset_index(drop=True)

    def last_real_open_ms(self, exchange: str, market: str, symbol: str, timeframe: str) -> int | None:
        frame = self.read(exchange, market, symbol, timeframe)
        if frame.empty:
            return None
        real = frame.loc[~frame["is_synthetic"].astype(bool)]
        if real.empty:
            return None
        return int(real["open_time_ms"].max())

    def read_metadata(self, exchange: str, market: str, symbol: str, timeframe: str) -> dict | None:
        path = self.metadata_path(exchange, market, symbol, timeframe)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def upsert(
        self,
        incoming: pd.DataFrame,
        *,
        exchange: str,
        market: str,
        symbol: str,
        timeframe: str,
        now_ms: int,
        fetch: FetchMeta | None = None,
    ) -> tuple[pd.DataFrame, NormalizeResult]:
        """Merge new rows into the stored series, then rewrite it atomically.

        Synthetic gap-fills are rebuilt from the real candles so a bar that
        arrives later replaces a flat fill at the same open time.
        """

        existing = self.read(exchange, market, symbol, timeframe)
        if not existing.empty:
            existing = existing.loc[~existing["is_synthetic"].astype(bool)]
        if existing.empty:
            combined = incoming
        elif incoming.empty:
            combined = existing
        else:
            combined = pd.concat([existing, incoming], ignore_index=True)
        frame, stats = normalize_ohlcv(
            combined,
            timeframe=timeframe,
            symbol=symbol,
            exchange=exchange,
            market=market,
            now_ms=now_ms,
        )
        if frame.empty:
            raise DataError(f"no closed candles to store for {symbol} {timeframe}")
        self.write_candles(
            frame,
            stats,
            exchange=exchange,
            market=market,
            symbol=symbol,
            timeframe=timeframe,
            fetch=fetch,
        )
        return frame, stats

    def write_candles(
        self,
        frame: pd.DataFrame,
        stats: NormalizeResult,
        *,
        exchange: str,
        market: str,
        symbol: str,
        timeframe: str,
        fetch: FetchMeta | None = None,
    ) -> Path:
        if frame.empty:
            raise DataError("refusing to write an empty candle file")
        assert_availability_clock(frame, timeframe)
        path = self.candle_path(exchange, market, symbol, timeframe)
        _atomic_parquet(path, frame)
        previous = self.read_metadata(exchange, market, symbol, timeframe) or {}
        fetches = list(previous.get("fetches") or [])
        if fetch is not None:
            fetches.append(fetch.to_dict())
        metadata = _series_metadata(
            frame,
            stats,
            exchange=exchange,
            market=market,
            symbol=symbol,
            timeframe=timeframe,
            fetches=fetches,
        )
        _atomic_json(self.metadata_path(exchange, market, symbol, timeframe), metadata)
        return path

    def write_report(self, exchange: str, market: str, symbol: str, report: dict) -> Path:
        path = self.report_path(exchange, market, symbol)
        _atomic_json(path, report)
        return path

    def align(
        self,
        symbol: str,
        *,
        exchange: str = "binance",
        market: str = "usdm",
        base_timeframe: str = "15m",
        higher_timeframes: tuple[str, ...] = ("1h", "4h"),
        start_ms: int | None = None,
        as_of_ms: int | None = None,
    ) -> pd.DataFrame:
        """Attach closed higher-timeframe candles to each base bar.

        ``start_ms`` limits the base window only. Higher timeframes keep the
        prior closed bar so the first base row in the window still resolves.
        """

        base = self.read(
            exchange,
            market,
            symbol,
            base_timeframe,
            start_ms=start_ms,
            as_of_ms=as_of_ms,
        )
        higher = {
            timeframe: self.read(exchange, market, symbol, timeframe, as_of_ms=as_of_ms)
            for timeframe in higher_timeframes
        }
        frame, audit = align_frames(base, higher)
        if not audit["passed"]:
            raise LookaheadError(audit["detail"])
        return frame


def assert_availability_clock(frame: pd.DataFrame, timeframe: str) -> None:
    """Reject a series whose usable time is anything other than the candle close."""

    step = interval_ms(timeframe)
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    ready = frame["available_at_ms"].to_numpy(dtype=np.int64)
    if len(opens) and not np.all(ready == opens + step):
        raise DataIntegrityError("available_at_ms must equal open_time_ms + interval_ms")
    if len(opens) >= 2 and np.any(np.diff(opens) <= 0):
        raise DataIntegrityError("open_time_ms must be strictly increasing")


def align_frames(
    base: pd.DataFrame,
    higher_frames: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict]:
    """Left-join each higher timeframe on candle-close time.

    The higher candle kept for a base bar is the latest one whose close is
    at or before the base bar's close. The join result is audited against
    ``latest_closed_open``.
    """

    if base.empty:
        return base.copy(), {
            "passed": True,
            "base": None,
            "rows": 0,
            "mismatches": 0,
            "higher": {},
            "detail": "empty base series",
        }
    base_timeframe = str(base["timeframe"].iloc[0])
    out = base.sort_values("available_at_ms", kind="mergesort")
    for timeframe, higher in higher_frames.items():
        if INTERVAL_MS[timeframe] <= INTERVAL_MS[base_timeframe]:
            raise DataError(f"{timeframe} must be coarser than the base timeframe {base_timeframe}")
        if higher.empty:
            _attach_empty(out, timeframe)
            continue
        right = _project_higher(higher, timeframe)
        out = pd.merge_asof(out, right, on="available_at_ms", direction="backward", allow_exact_matches=True)
    audit = audit_alignment(out, higher_frames, base_timeframe=base_timeframe)
    return out.reset_index(drop=True), audit


def audit_alignment(
    aligned: pd.DataFrame,
    higher_frames: dict[str, pd.DataFrame],
    *,
    base_timeframe: str,
) -> dict:
    """Check that each joined higher-timeframe open is the last one already closed."""

    decisions = aligned["available_at_ms"].to_numpy(dtype=np.int64)
    higher_report: dict[str, dict[str, int]] = {}
    violations = 0
    samples: list[str] = []
    for timeframe, higher in higher_frames.items():
        step = INTERVAL_MS[timeframe]
        expected = ((decisions - step) // step) * step
        opens = higher["open_time_ms"].to_numpy(dtype=np.int64) if not higher.empty else np.array([], dtype=np.int64)
        exists = np.isin(expected, opens) if len(opens) else np.zeros(len(expected), dtype=bool)
        column = f"tf{timeframe}_open_time_ms"
        joined = aligned[column].to_numpy(dtype=float)
        missing_join = np.isnan(joined)
        joined_int = np.where(missing_join, np.int64(-1), np.rint(joined)).astype(np.int64)
        matched = exists & ~missing_join & (joined_int == expected)
        missed = exists & ~matched
        too_new = ~missing_join & (joined_int > expected)
        bad = missed | too_new
        count = int(bad.sum())
        matched_rows = int((~missing_join).sum())
        if len(opens) and matched_rows == 0:
            count = max(count, len(aligned))
            samples.append(f"{timeframe} produced no joined rows")
        violations += count
        higher_report[timeframe] = {
            "mismatches": count,
            "unmatched": int((~exists & missing_join).sum()),
            "matched": matched_rows,
            "checked": int(len(aligned)),
        }
        if count and len(samples) < 3 and bad.any():
            index = int(np.flatnonzero(bad)[0])
            seen = None if missing_join[index] else int(joined_int[index])
            samples.append(
                f"{timeframe} at {format_utc(int(decisions[index]))}: "
                f"joined {seen}, expected {int(expected[index])}"
            )
    detail = "higher-timeframe candles match the last close at or before each base close"
    if samples:
        detail = "; ".join(samples)
    return {
        "passed": violations == 0,
        "base": base_timeframe,
        "rows": int(len(aligned)),
        "mismatches": violations,
        "higher": higher_report,
        "detail": detail,
    }


def _project_higher(frame: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    prefix = f"tf{timeframe}_"
    slim = frame.loc[:, list(_HIGHER_FIELDS)].sort_values("available_at_ms", kind="mergesort")
    renamed = slim.rename(columns={name: prefix + name for name in _HIGHER_FIELDS if name != "available_at_ms"})
    renamed = renamed.rename(columns={"available_at_ms": prefix + "available_at_ms"})
    renamed["available_at_ms"] = slim["available_at_ms"].to_numpy()
    return renamed


def _attach_empty(frame: pd.DataFrame, timeframe: str) -> None:
    prefix = f"tf{timeframe}_"
    for name in _HIGHER_FIELDS:
        frame[prefix + name] = np.nan


def _series_metadata(
    frame: pd.DataFrame,
    stats: NormalizeResult,
    *,
    exchange: str,
    market: str,
    symbol: str,
    timeframe: str,
    fetches: list[dict],
) -> dict:
    first = int(frame["open_time_ms"].iloc[0])
    last = int(frame["open_time_ms"].iloc[-1])
    ready = int(frame["available_at_ms"].iloc[-1])
    return {
        "exchange": exchange,
        "market": market,
        "symbol": symbol,
        "timeframe": timeframe,
        "interval_ms": interval_ms(timeframe),
        "availability_rule": AVAILABILITY_RULE,
        "rows": int(len(frame)),
        "synthetic_rows": int(frame["is_synthetic"].astype(bool).sum()),
        "first_open_time_ms": first,
        "last_open_time_ms": last,
        "last_available_at_ms": ready,
        "first_open_time_utc": format_utc(first),
        "last_open_time_utc": format_utc(last),
        "last_available_at_utc": format_utc(ready),
        "ingested_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ingest": stats.to_dict(),
        "fetches": fetches,
    }


def _atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".parquet.tmp")
    frame.to_parquet(temporary, index=False, engine="pyarrow")
    os.replace(temporary, path)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)
