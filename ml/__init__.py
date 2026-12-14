"""Trend scanning labels, the boosted trend model, and regime detection."""

__all__ = [
    "REGIME_VERSION",
    "RegimeError",
    "RegimeParams",
    "RegimeDetector",
    "SCANNER_VERSION",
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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
