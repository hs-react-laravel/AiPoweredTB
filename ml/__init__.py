"""Trend scanning, regime detection, direction probabilities, sequence models, fusion, and the strategy router."""

__all__ = [
    "DIRECTION_VERSION",
    "DirectionError",
    "DirectionParams",
    "GaussianDirection",
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "FusionError",
    "PredictionEngine",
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
    "TCN_VERSION",
    "TCNConfig",
    "TCNError",
    "TCNModel",
    "TemporalCNN",
    "ReturnModel",
    "run_comparison",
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
_FUSION = {
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "FusionError",
    "PredictionEngine",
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
    if name in _FUSION:
        from ml.signal_fusion import ENGINE_NAME, ENGINE_VERSION, FusionError, PredictionEngine

        return {
            "ENGINE_NAME": ENGINE_NAME,
            "ENGINE_VERSION": ENGINE_VERSION,
            "FusionError": FusionError,
            "PredictionEngine": PredictionEngine,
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
