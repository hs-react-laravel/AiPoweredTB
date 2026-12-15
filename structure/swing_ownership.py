"""Buyer and seller structural dominance.

Buyers own a bullish structure while its protected low is intact. Sellers
own a bearish structure while its protected high is intact. A close that
breaks the protected level hands ownership to the other side. A newer swing
that replaces the broken level restores the book at that close.
"""

from __future__ import annotations


def swing_ownership(structure: str, *, high_broken: bool, low_broken: bool) -> str:
    """Return ``buyer``, ``seller``, or ``none``."""

    if structure == "bullish":
        return "seller" if low_broken else "buyer"
    if structure == "bearish":
        return "buyer" if high_broken else "seller"
    if low_broken and not high_broken:
        return "seller"
    if high_broken and not low_broken:
        return "buyer"
    return "none"
