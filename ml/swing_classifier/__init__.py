"""Next-swing classification at the micro, intermediate, and major scales."""

from ml.swing_classifier.calibrate import SwingError
from ml.swing_classifier.predict import SWING_NAME, SWING_VERSION, SwingClassifier
from ml.swing_classifier.train import SwingParams, train_swing_classifier

__all__ = [
    "SWING_NAME",
    "SWING_VERSION",
    "SwingClassifier",
    "SwingError",
    "SwingParams",
    "train_swing_classifier",
]
