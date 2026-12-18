"""Cross-scale structural context for swing classifiers (experiment 1.1.4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml.swing_classifier.calibrate import NAMED_RELATIONS
from structure.active_development import ACTIVE_DEVELOPMENT_COLUMNS, active_development_columns
from structure.directional_change import DirectionalChange
from structure.multi_scale import SCALES
from structure.structure_state import read_structure

_SCALE_NAMES = tuple(scale.name for scale in SCALES)
_RELATION_CODE = {name: float(index + 1) for index, name in enumerate(NAMED_RELATIONS)}

_GROUP_A_SUFFIXES = (
    "structure_side",
    "last_relation",
    "last_direction",
    "leg_atr",
    "active_leg_atr",
    "active_leg_age",
    "confirmation_progress",
)

MULTI_SCALE_COLUMNS = tuple(
    f"{scale}_{suffix}" for scale in _SCALE_NAMES for suffix in _GROUP_A_SUFFIXES
) + (
    "micro_intermediate_agreement",
    "micro_major_agreement",
    "intermediate_major_agreement",
    "all_scales_agree",
    "cross_scale_divergence",
    "countertrend_leg",
    "major_range_position",
    "intermediate_range_position",
    "distance_major_high_atr",
    "distance_major_low_atr",
    "major_retracement_ratio",
    "micro_vs_major_leg_ratio",
)


@dataclass(frozen=True)
class ScaleRuntime:
    """One scale's causal structure snapshot per bar."""

    swings: tuple
    states: tuple
    clock: object
    structure_side: np.ndarray
    retracement: np.ndarray
    leg_atr: np.ndarray
    last_direction: np.ndarray
    last_relation_code: np.ndarray
    active_leg_atr: np.ndarray
    active_leg_age: np.ndarray
    confirmation_progress: np.ndarray
    last_high: np.ndarray
    last_low: np.ndarray


def _encode_relation(values: np.ndarray) -> np.ndarray:
    out = np.zeros(values.shape[0], dtype=np.float64)
    for index, raw in enumerate(values):
        code = _RELATION_CODE.get(str(raw), 0.0)
        out[index] = code
    return out


def _pivot_levels(count: int, swings) -> tuple[np.ndarray, np.ndarray]:
    last_high = np.full(count, np.nan, dtype=np.float64)
    last_low = np.full(count, np.nan, dtype=np.float64)
    ordered = tuple(sorted(swings, key=lambda swing: (swing.confirm_index, swing.pivot_index, swing.direction)))
    swing_index = 0
    high_price = np.nan
    low_price = np.nan
    for bar in range(count):
        while swing_index < len(ordered) and int(ordered[swing_index].confirm_index) <= bar:
            swing = ordered[swing_index]
            if swing.direction == "up":
                high_price = float(swing.pivot_price)
            elif swing.direction == "down":
                low_price = float(swing.pivot_price)
            swing_index += 1
        last_high[bar] = high_price
        last_low[bar] = low_price
    return last_high, last_low


def _structure_side_from_states(states) -> np.ndarray:
    count = len(states)
    side = np.zeros(count, dtype=np.float64)
    retracement = np.zeros(count, dtype=np.float64)
    for state in states:
        index = int(state.index)
        if state.structure == "bullish":
            side[index] = 1.0
        elif state.structure == "bearish":
            side[index] = -1.0
        if state.retracement is not None and np.isfinite(state.retracement):
            retracement[index] = float(state.retracement)
    return side, retracement


def build_scale_runtimes(
    candles: pd.DataFrame,
    atr: np.ndarray,
    *,
    swing_clock_fn,
    structure_columns_fn,
    active_development: bool,
) -> dict[str, ScaleRuntime]:
    """Detect every scale once and materialize cross-scale inputs."""

    count = len(candles)
    high = candles["high"].to_numpy(dtype=np.float64)
    low = candles["low"].to_numpy(dtype=np.float64)
    close = candles["close"].to_numpy(dtype=np.float64)
    runtimes: dict[str, ScaleRuntime] = {}
    for scale in SCALES:
        name = scale.name
        swings = DirectionalChange(scale.atr_multiple, scale.name).detect(candles, atr)
        states = read_structure(candles, swings)
        clock = swing_clock_fn(swings, atr)
        structure = structure_columns_fn(states, clock, close, atr)
        side, retracement = _structure_side_from_states(states)
        if active_development:
            active = active_development_columns(high, low, close, atr, scale.atr_multiple)
            active_leg_atr = active["active_leg_atr"]
            active_leg_age = active["active_leg_age"]
            confirmation = active["confirmation_progress"]
        else:
            active_leg_atr = np.zeros(count, dtype=np.float64)
            active_leg_age = np.zeros(count, dtype=np.float64)
            confirmation = np.zeros(count, dtype=np.float64)
        last_high, last_low = _pivot_levels(count, swings)
        runtimes[name] = ScaleRuntime(
            swings=swings,
            states=states,
            clock=clock,
            structure_side=side,
            retracement=retracement,
            leg_atr=structure.get("leg_atr", clock.leg_atr),
            last_direction=clock.last_direction,
            last_relation_code=_encode_relation(clock.last_relation),
            active_leg_atr=active_leg_atr,
            active_leg_age=active_leg_age,
            confirmation_progress=confirmation,
            last_high=last_high,
            last_low=last_low,
        )
    return runtimes


def _agreement(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    same = np.sign(left) == np.sign(right)
    non_zero = (left != 0.0) & (right != 0.0)
    return (same & non_zero).astype(np.float64)


def _attach_group_columns(
    frame: pd.DataFrame,
    runtimes: dict[str, ScaleRuntime],
    close: np.ndarray,
    atr: np.ndarray,
) -> pd.DataFrame:
    out = frame.copy()
    count = len(frame)
    for name in _SCALE_NAMES:
        runtime = runtimes[name]
        out[f"{name}_structure_side"] = runtime.structure_side
        out[f"{name}_last_relation"] = runtime.last_relation_code
        out[f"{name}_last_direction"] = runtime.last_direction
        out[f"{name}_leg_atr"] = runtime.leg_atr
        out[f"{name}_active_leg_atr"] = runtime.active_leg_atr
        out[f"{name}_active_leg_age"] = runtime.active_leg_age
        out[f"{name}_confirmation_progress"] = runtime.confirmation_progress

    micro = runtimes["micro"].structure_side
    intermediate = runtimes["intermediate"].structure_side
    major = runtimes["major"].structure_side
    stacked = np.column_stack([micro, intermediate, major])
    out["micro_intermediate_agreement"] = _agreement(micro, intermediate)
    out["micro_major_agreement"] = _agreement(micro, major)
    out["intermediate_major_agreement"] = _agreement(intermediate, major)
    all_same = (micro == intermediate) & (intermediate == major) & (micro != 0.0)
    out["all_scales_agree"] = all_same.astype(np.float64)
    out["cross_scale_divergence"] = np.std(stacked, axis=1)

    micro_dir = runtimes["micro"].last_direction
    out["countertrend_leg"] = ((micro_dir * major) < 0.0).astype(np.float64)

    major_high = runtimes["major"].last_high
    major_low = runtimes["major"].last_low
    inter_high = runtimes["intermediate"].last_high
    inter_low = runtimes["intermediate"].last_low
    width_major = major_high - major_low
    width_inter = inter_high - inter_low
    valid_major = np.isfinite(width_major) & (width_major > 0)
    valid_inter = np.isfinite(width_inter) & (width_inter > 0)
    major_pos = np.zeros(count, dtype=np.float64)
    inter_pos = np.zeros(count, dtype=np.float64)
    major_pos[valid_major] = (close[valid_major] - major_low[valid_major]) / width_major[valid_major]
    inter_pos[valid_inter] = (close[valid_inter] - inter_low[valid_inter]) / width_inter[valid_inter]
    out["major_range_position"] = np.clip(major_pos, 0.0, 1.0)
    out["intermediate_range_position"] = np.clip(inter_pos, 0.0, 1.0)

    atr_safe = np.where(np.isfinite(atr) & (atr > 0), atr, np.nan)
    dist_high = np.full(count, np.nan, dtype=np.float64)
    dist_low = np.full(count, np.nan, dtype=np.float64)
    valid_high = np.isfinite(major_high) & np.isfinite(atr_safe)
    valid_low = np.isfinite(major_low) & np.isfinite(atr_safe)
    dist_high[valid_high] = (major_high[valid_high] - close[valid_high]) / atr_safe[valid_high]
    dist_low[valid_low] = (close[valid_low] - major_low[valid_low]) / atr_safe[valid_low]
    out["distance_major_high_atr"] = dist_high
    out["distance_major_low_atr"] = dist_low
    out["major_retracement_ratio"] = runtimes["major"].retracement

    major_leg = runtimes["major"].leg_atr
    micro_active = runtimes["micro"].active_leg_atr
    ratio = np.zeros(count, dtype=np.float64)
    valid_ratio = np.isfinite(major_leg) & (major_leg > 0) & np.isfinite(micro_active)
    ratio[valid_ratio] = micro_active[valid_ratio] / major_leg[valid_ratio]
    out["micro_vs_major_leg_ratio"] = ratio
    return out


def attach_multi_scale_context(
    frame: pd.DataFrame,
    candles: pd.DataFrame,
    atr: np.ndarray,
    runtimes: dict[str, ScaleRuntime],
) -> pd.DataFrame:
    close = candles["close"].to_numpy(dtype=np.float64)
    return _attach_group_columns(frame, runtimes, close, atr)