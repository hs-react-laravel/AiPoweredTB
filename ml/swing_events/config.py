"""Configuration for swing-scale prediction events (E1–E6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

EVENT_E1 = "E1"
EVENT_E2 = "E2"
EVENT_E3 = "E3"
EVENT_E4 = "E4"
EVENT_E5 = "E5"
EVENT_E6 = "E6"

EVENT_NAMES: tuple[str, ...] = (
    EVENT_E1,
    EVENT_E2,
    EVENT_E3,
    EVENT_E4,
    EVENT_E5,
    EVENT_E6,
)

EVENT_LABELS: Mapping[str, str] = {
    EVENT_E1: "swing_confirmation",
    EVENT_E2: "break_of_structure",
    EVENT_E3: "change_of_character",
    EVENT_E4: "structure_change",
    EVENT_E5: "significant_retracement",
    EVENT_E6: "periodic_refresh",
}

# When several events fire on one bar, the lowest rank wins (one prediction per scale).
EVENT_PRIORITY: Mapping[str, int] = {
    EVENT_E1: 0,
    EVENT_E2: 1,
    EVENT_E3: 2,
    EVENT_E4: 3,
    EVENT_E5: 4,
    EVENT_E6: 5,
}

STRUCTURE_INPUT_COLUMNS: tuple[str, ...] = (
    "bars_since_swing",
    "structure_bos",
    "structure_choch",
    "structure_side",
    "structure_retracement",
    "has_swing",
    "last_relation",
)


@dataclass(frozen=True)
class EventConfig:
    """Thresholds and enable flags for event detection and sampling."""

    retracement_threshold: float = 0.50
    max_refresh_bars: int = 48
    require_ready: bool = True
    enabled: tuple[str, ...] = EVENT_NAMES

    def __post_init__(self) -> None:
        if not 0.0 < self.retracement_threshold <= 1.0:
            raise ValueError("retracement_threshold must be in (0, 1]")
        if self.max_refresh_bars < 1:
            raise ValueError("max_refresh_bars must be at least 1")
        unknown = set(self.enabled) - set(EVENT_NAMES)
        if unknown:
            raise ValueError(f"unknown event ids: {sorted(unknown)}")

    def is_enabled(self, event_id: str) -> bool:
        return event_id in self.enabled


DEFAULT_CONFIG = EventConfig()


def event_config_from_swing_params(params: object | None, horizon: int) -> EventConfig | None:
    """Return None when event sampling is disabled on ``params``."""

    if params is not None and not getattr(params, "event_sampling", True):
        return None
    retracement = 0.50
    max_refresh: int | None = None
    if params is not None:
        retracement = float(getattr(params, "retracement_threshold", 0.50))
        max_refresh = getattr(params, "max_refresh_bars", None)
    if max_refresh is not None:
        return event_config_for_horizon(
            horizon,
            retracement_threshold=retracement,
            max_refresh_bars=int(max_refresh),
        )
    return event_config_for_horizon(horizon, retracement_threshold=retracement)


def event_config_for_horizon(
    horizon: int,
    *,
    retracement_threshold: float = 0.50,
    max_refresh_bars: int | None = None,
) -> EventConfig:
    """Scale periodic refresh (E6) to the coverage horizon when not overridden."""

    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    refresh = max_refresh_bars if max_refresh_bars is not None else max(int(horizon), 1)
    return EventConfig(
        retracement_threshold=retracement_threshold,
        max_refresh_bars=refresh,
    )