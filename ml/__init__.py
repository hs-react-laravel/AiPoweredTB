"""Trend scanning, regime detection, direction probabilities, sequence models, fusion, swing classification, and the strategy router."""

__all__ = [
    "DIRECTION_VERSION",
    "DirectionError",
    "DirectionParams",
    "DirectionPredictor",
    "GaussianDirection",
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "FusionError",
    "PredictionEngine",
    "PREDICTOR_VERSION",
    "PredictorError",
    "PredictorParams",
    "INTELLIGENCE_NAME",
    "REGIME_VERSION",
    "RegimeError",
    "RegimeParams",
    "RegimeDetector",
    "SCANNER_VERSION",
    "SELECTOR_VERSION",
    "SelectorError",
    "SelectorParams",
    "StrategySelector",
    "SWING_NAME",
    "SWING_VERSION",
    "SwingClassifier",
    "SwingError",
    "SwingParams",
    "TCN_VERSION",
    "TCNConfig",
    "TCNError",
    "TCNModel",
    "TemporalCNN",
    "ReturnModel",
    "run_comparison",
    "train_swing_classifier",
    "TrendScanError",
    "TrendScanParams",
    "TrendScanner",
]

_SCANNER = {
    "SCANNER_VERSION",
    "TrendScanError",
    "TrendScanParams",
    "TrendScanner",
}
_REGIME = {
    "REGIME_VERSION",
    "RegimeError",
    "RegimeParams",
    "RegimeDetector",
}
_SELECTOR = {
    "INTELLIGENCE_NAME",
    "SELECTOR_VERSION",
    "SelectorError",
    "SelectorParams",
    "StrategySelector",
}
_DIRECTION = {
    "DIRECTION_VERSION",
    "DirectionError",
    "DirectionParams",
    "GaussianDirection",
}
_PREDICTOR = {
    "PREDICTOR_VERSION",
    "PredictorError",
    "PredictorParams",
    "DirectionPredictor",
}
_FUSION = {
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "FusionError",
    "PredictionEngine",
}
_SWING = {
    "SWING_NAME",
    "SWING_VERSION",
    "SwingClassifier",
    "SwingError",
    "SwingParams",
    "train_swing_classifier",
}
_TCN = {
    "TCN_VERSION",
    "TCNConfig",
    "TCNError",
    "TCNModel",
    "TemporalCNN",
    "ReturnModel",
    "run_comparison",
}


def __getattr__(name: str):
    if name in _SCANNER:
        from ml.trend_scanner import SCANNER_VERSION, TrendScanError, TrendScanParams, TrendScanner

        return {
            "SCANNER_VERSION": SCANNER_VERSION,
            "TrendScanError": TrendScanError,
            "TrendScanParams": TrendScanParams,
            "TrendScanner": TrendScanner,
        }[name]
    if name in _REGIME:
        from ml.regime_detector import REGIME_VERSION, RegimeDetector, RegimeError, RegimeParams

        return {
            "REGIME_VERSION": REGIME_VERSION,
            "RegimeError": RegimeError,
            "RegimeParams": RegimeParams,
            "RegimeDetector": RegimeDetector,
        }[name]
    if name in _SELECTOR:
        from ml.strategy_selector import (
            INTELLIGENCE_NAME,
            SELECTOR_VERSION,
            SelectorError,
            SelectorParams,
            StrategySelector,
        )

        return {
            "INTELLIGENCE_NAME": INTELLIGENCE_NAME,
            "SELECTOR_VERSION": SELECTOR_VERSION,
            "SelectorError": SelectorError,
            "SelectorParams": SelectorParams,
            "StrategySelector": StrategySelector,
        }[name]
    if name in _DIRECTION:
        from ml.gaussian_direction import DIRECTION_VERSION, DirectionError, DirectionParams, GaussianDirection

        return {
            "DIRECTION_VERSION": DIRECTION_VERSION,
            "DirectionError": DirectionError,
            "DirectionParams": DirectionParams,
            "GaussianDirection": GaussianDirection,
        }[name]
    if name in _PREDICTOR:
        from ml.direction_predictor import PREDICTOR_VERSION, DirectionPredictor, PredictorError, PredictorParams

        return {
            "PREDICTOR_VERSION": PREDICTOR_VERSION,
            "PredictorError": PredictorError,
            "PredictorParams": PredictorParams,
            "DirectionPredictor": DirectionPredictor,
        }[name]
    if name in _FUSION:
        from ml.signal_fusion import ENGINE_NAME, ENGINE_VERSION, FusionError, PredictionEngine

        return {
            "ENGINE_NAME": ENGINE_NAME,
            "ENGINE_VERSION": ENGINE_VERSION,
            "FusionError": FusionError,
            "PredictionEngine": PredictionEngine,
        }[name]
    if name in _SWING:
        from ml.swing_classifier import (
            SWING_NAME,
            SWING_VERSION,
            SwingClassifier,
            SwingError,
            SwingParams,
            train_swing_classifier,
        )

        return {
            "SWING_NAME": SWING_NAME,
            "SWING_VERSION": SWING_VERSION,
            "SwingClassifier": SwingClassifier,
            "SwingError": SwingError,
            "SwingParams": SwingParams,
            "train_swing_classifier": train_swing_classifier,
        }[name]
    if name in _TCN:
        from ml.temporal_cnn import TCN_VERSION, TCNConfig, TCNError, TCNModel, TemporalCNN, ReturnModel
        from ml.tcn_study import run_comparison

        return {
            "TCN_VERSION": TCN_VERSION,
            "TCNConfig": TCNConfig,
            "TCNError": TCNError,
            "TCNModel": TCNModel,
            "TemporalCNN": TemporalCNN,
            "ReturnModel": ReturnModel,
            "run_comparison": run_comparison,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
