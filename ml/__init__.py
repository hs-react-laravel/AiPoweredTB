"""Trend scanning labels and the boosted trend model."""

__all__ = [
    "SCANNER_VERSION",
    "TrendScanError",
    "TrendScanParams",
    "TrendScanner",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from ml.trend_scanner import SCANNER_VERSION, TrendScanError, TrendScanParams, TrendScanner

    return {
        "SCANNER_VERSION": SCANNER_VERSION,
        "TrendScanError": TrendScanError,
        "TrendScanParams": TrendScanParams,
        "TrendScanner": TrendScanner,
    }[name]
