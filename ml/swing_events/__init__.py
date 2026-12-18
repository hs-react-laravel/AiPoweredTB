"""Shared swing-scale prediction events (E1–E6)."""

from ml.swing_events.config import (
    DEFAULT_CONFIG,
    EVENT_E1,
    EVENT_E2,
    EVENT_E3,
    EVENT_E4,
    EVENT_E5,
    EVENT_E6,
    EVENT_LABELS,
    EVENT_NAMES,
    EVENT_PRIORITY,
    EventConfig,
)
from ml.swing_events.detector import detect_events, event_column, fired_event_ids, primary_event_id
from ml.swing_events.evaluate import event_counts, summarize_sampling
from ml.swing_events.sampler import attach_event_flags, prediction_mask, sample_prediction_bars

__all__ = [
    "DEFAULT_CONFIG",
    "EVENT_E1",
    "EVENT_E2",
    "EVENT_E3",
    "EVENT_E4",
    "EVENT_E5",
    "EVENT_E6",
    "EVENT_LABELS",
    "EVENT_NAMES",
    "EVENT_PRIORITY",
    "EventConfig",
    "attach_event_flags",
    "detect_events",
    "event_column",
    "event_counts",
    "fired_event_ids",
    "prediction_mask",
    "primary_event_id",
    "sample_prediction_bars",
    "summarize_sampling",
]