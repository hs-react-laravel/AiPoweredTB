"""Swing classifier 1.2.0 production release tooling."""

from ml.swing_classifier.production.config import RELEASE_VERSION, default_release_spec_path
from ml.swing_classifier.production.predictor import ProductionSwingClassifier, format_prediction_record

__all__ = [
    "RELEASE_VERSION",
    "ProductionSwingClassifier",
    "default_release_spec_path",
    "format_prediction_record",
]