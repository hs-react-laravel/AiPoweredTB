"""Trend scanning, regime detection, and the strategy router."""

__all__ = [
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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
