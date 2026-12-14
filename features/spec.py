"""Versioned feature definitions.

``FEATURE_SPEC_VERSION`` is the bundle. Each definition has its own version
so a formula can change without pretending the others did. Bump the feature
version and the bundle version together when a formula, a code map, or the
ribbon lengths change. Indicator lengths live on ``FeatureParams``; a
non-default set is a different spec id, so it cannot be read as ``1.0.0``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal

from features.errors import FeatureError
from features.ribbon import RIBBON_LENGTHS

FEATURE_SPEC_VERSION = "1.0.0"

FeatureKind = Literal["continuous", "state", "event"]


@dataclass(frozen=True)
class FeatureParams:
    """Lengths and windows for spec ``1.0.0``.

    Ribbon EMA lengths are not a parameter. They belong to the ribbon
    definitions and change only with a version bump.
    """

    ema_length: int = 20
    rsi_length: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_length: int = 14
    volume_window: int = 20
    vol_window: int = 20
    momentum_length: int = 10
    swing_left: int = 3
    swing_right: int = 3
    norm_window: int = 96

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def validate(self) -> None:
        integers = {
            "ema_length": self.ema_length,
            "rsi_length": self.rsi_length,
            "macd_fast": self.macd_fast,
            "macd_slow": self.macd_slow,
            "macd_signal": self.macd_signal,
            "atr_length": self.atr_length,
            "volume_window": self.volume_window,
            "vol_window": self.vol_window,
            "momentum_length": self.momentum_length,
            "swing_left": self.swing_left,
            "swing_right": self.swing_right,
            "norm_window": self.norm_window,
        }
        for name, value in integers.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise FeatureError(f"{name} must be a positive integer")
        if self.macd_fast >= self.macd_slow:
            raise FeatureError("macd_fast must be shorter than macd_slow")
        if self.norm_window < 2:
            raise FeatureError("norm_window must be at least 2")


@dataclass(frozen=True)
class FeatureDefinition:
    """One column the pipeline promises to produce."""

    name: str
    version: str
    kind: FeatureKind
    normalize: bool
    formula: str


def definitions(params: FeatureParams) -> tuple[FeatureDefinition, ...]:
    """Column order is part of the spec. Do not reorder without a version bump."""

    atr = params.atr_length
    ribbons = ",".join(str(length) for length in RIBBON_LENGTHS)
    items = (
        FeatureDefinition(
            "ema_dist",
            "1.0.0",
            "continuous",
            True,
            f"(close - EMA({params.ema_length})) / ATR({atr}); EMA seeds with the SMA of the first length closes",
        ),
        FeatureDefinition(
            "rsi",
            "1.0.0",
            "continuous",
            True,
            f"Wilder RSI({params.rsi_length}); 100 when average loss is 0, 0 when average gain is 0, 50 when both are 0",
        ),
        FeatureDefinition(
            "macd_hist",
            "1.0.0",
            "continuous",
            True,
            f"(MACD({params.macd_fast},{params.macd_slow}) - signal EMA({params.macd_signal})) / ATR({atr})",
        ),
        FeatureDefinition(
            "atr_pct",
            "1.0.0",
            "continuous",
            True,
            f"Wilder ATR({atr}) / close",
        ),
        FeatureDefinition(
            "volume_ratio",
            "1.0.0",
            "continuous",
            True,
            f"volume / SMA(volume, {params.volume_window})",
        ),
        FeatureDefinition(
            "realized_vol",
            "1.0.0",
            "continuous",
            True,
            f"sample std (ddof=1) of log close-to-close returns over {params.vol_window} bars",
        ),
        FeatureDefinition(
            "momentum",
            "1.0.0",
            "continuous",
            True,
            f"close / close[{params.momentum_length} bars ago] - 1",
        ),
        FeatureDefinition(
            "dstack",
            "1.0.0",
            "state",
            False,
            f"signed direction-stack depth on EMAs [{ribbons}], fast to slow; a tie is bullish",
        ),
        FeatureDefinition(
            "tstack",
            "1.0.0",
            "state",
            False,
            f"signed trend-stack depth on EMAs [{ribbons}], slow to fast; a tie is bullish",
        ),
        FeatureDefinition(
            "phase",
            "1.0.0",
            "state",
            False,
            "ribbon envelope code: same=0, d_above=1, t_above=2, d_wraps=3, t_wraps=4, overlap=5",
        ),
        FeatureDefinition(
            "phase_stack",
            "1.0.0",
            "state",
            False,
            "1 when the direction stack is a full bull stack, -1 when it is a full bear stack, else 0",
        ),
        FeatureDefinition(
            "spread",
            "1.0.0",
            "continuous",
            True,
            f"(max ribbon EMA - min ribbon EMA) / ATR({atr})",
        ),
        FeatureDefinition(
            "leap_d",
            "1.0.0",
            "continuous",
            True,
            "on an envelope change, signed dstack minus the previous signed dstack; 0 on any other ready bar",
        ),
        FeatureDefinition(
            "leap_t",
            "1.0.0",
            "continuous",
            True,
            "on an envelope change, signed tstack minus the previous signed tstack; 0 on any other ready bar",
        ),
        FeatureDefinition(
            "swing_high",
            "1.0.0",
            "event",
            False,
            f"1 on the bar that confirms a fractal swing high (left={params.swing_left}, right={params.swing_right})",
        ),
        FeatureDefinition(
            "swing_low",
            "1.0.0",
            "event",
            False,
            f"1 on the bar that confirms a fractal swing low (left={params.swing_left}, right={params.swing_right})",
        ),
        FeatureDefinition(
            "hh",
            "1.0.0",
            "event",
            False,
            "1 when a newly confirmed swing high is strictly above the previous confirmed swing high",
        ),
        FeatureDefinition(
            "hl",
            "1.0.0",
            "event",
            False,
            "1 when a newly confirmed swing low is strictly above the previous confirmed swing low",
        ),
        FeatureDefinition(
            "lh",
            "1.0.0",
            "event",
            False,
            "1 when a newly confirmed swing high is strictly below the previous confirmed swing high",
        ),
        FeatureDefinition(
            "ll",
            "1.0.0",
            "event",
            False,
            "1 when a newly confirmed swing low is strictly below the previous confirmed swing low",
        ),
        FeatureDefinition(
            "bos_up",
            "1.0.0",
            "event",
            False,
            "1 when close breaks the swing high that was already confirmed before this bar; the level is consumed once",
        ),
        FeatureDefinition(
            "bos_down",
            "1.0.0",
            "event",
            False,
            "1 when close breaks the swing low that was already confirmed before this bar; the level is consumed once",
        ),
        FeatureDefinition(
            "support_dist",
            "1.0.0",
            "continuous",
            True,
            f"(close - latest confirmed swing low) / ATR({atr})",
        ),
        FeatureDefinition(
            "resistance_dist",
            "1.0.0",
            "continuous",
            True,
            f"(latest confirmed swing high - close) / ATR({atr})",
        ),
    )
    names = [item.name for item in items]
    if len(names) != len(set(names)):
        raise FeatureError("feature names must be unique")
    if any(name.endswith("_z") for name in names):
        raise FeatureError("feature names must not end in _z; that suffix is the rolling z-score")
    return items


def spec_version(params: FeatureParams) -> str:
    if params == FeatureParams():
        return FEATURE_SPEC_VERSION
    return f"{FEATURE_SPEC_VERSION}+{params.fingerprint()}"


def manifest(params: FeatureParams) -> dict:
    """JSON-ready description of the columns this parameter set produces."""

    columns = definitions(params)
    return {
        "feature_spec_version": spec_version(params),
        "bundle_version": FEATURE_SPEC_VERSION,
        "parameters": asdict(params),
        "ribbon_lengths": list(RIBBON_LENGTHS),
        "normalization": f"rolling z-score, window={params.norm_window}, population std, min_periods=window",
        "features": [
            {
                "name": item.name,
                "version": item.version,
                "kind": item.kind,
                "normalize": item.normalize,
                "formula": item.formula,
            }
            for item in columns
        ],
    }


def output_columns(params: FeatureParams) -> tuple[str, ...]:
    """Identity columns, then raw features, then ``{name}_z`` for normalized ones."""

    columns = definitions(params)
    names = tuple(item.name for item in columns)
    scaled = tuple(f"{item.name}_z" for item in columns if item.normalize)
    return ("open_time_ms", "available_at_ms", *names, *scaled)
