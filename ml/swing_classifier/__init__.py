"""Next-swing classification at the micro, intermediate, and major scales."""

from ml.swing_classifier.calibrate import SwingError
from ml.swing_classifier.predict import SWING_NAME, SWING_VERSION, SwingClassifier

__all__ = [
    "SWING_NAME",
    "SWING_VERSION",
    "SwingClassifier",
    "SwingError",
    "SwingParams",
    "train_swing_classifier",
]

_LAZY_EXPORTS = frozenset({"SwingParams", "train_swing_classifier"})


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        from ml.swing_classifier import train as train_module

        return getattr(train_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))