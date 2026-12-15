"""ATR swings and the real-time market structure reader."""

from structure.classifier import PATTERNS, RELATIONS
from structure.directional_change import DirectionalChange, directional_change
from structure.errors import StructureError
from structure.multi_scale import ATR_LENGTH, SCALES, Scale, ScaleResult, detect_scales
from structure.structure_state import BarState, read_structure, state_frame
from structure.swing_detector import prefix_until
from structure.swing_geometry import Swing, swing_frame, visible_swings
from structure.zigzag import ZigZag, zigzag

__all__ = [
    "ATR_LENGTH",
    "PATTERNS",
    "RELATIONS",
    "SCALES",
    "BarState",
    "DirectionalChange",
    "Scale",
    "ScaleResult",
    "StructureError",
    "Swing",
    "ZigZag",
    "detect_scales",
    "directional_change",
    "prefix_until",
    "read_structure",
    "state_frame",
    "swing_frame",
    "visible_swings",
    "zigzag",
]
