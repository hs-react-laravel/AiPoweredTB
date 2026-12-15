"""Support and resistance from confirmed turning points.

A swing low is support. A swing high is resistance. The zone is born at its
confirmation close. A later close strictly through the price breaks it.
The nearest support is the highest unbroken low at or below the close. The
nearest resistance is the lowest unbroken high at or above the close.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Zone:
    """One confirmed turning price."""

    kind: str
    price: float
    pivot_index: int
    confirmed_at_ms: int
    broken: bool


def fresh_zone(kind: str, price: float, pivot_index: int, confirmed_at_ms: int) -> Zone:
    if kind not in ("support", "resistance"):
        raise ValueError(kind)
    return Zone(kind, float(price), int(pivot_index), int(confirmed_at_ms), False)


def break_zones(zones: tuple[Zone, ...], close: float) -> tuple[Zone, ...]:
    """Mark zones this close has traded through."""

    updated: list[Zone] = []
    for zone in zones:
        broken = zone.broken
        if not broken and zone.kind == "support" and close < zone.price:
            broken = True
        if not broken and zone.kind == "resistance" and close > zone.price:
            broken = True
        if broken == zone.broken:
            updated.append(zone)
        else:
            updated.append(
                Zone(zone.kind, zone.price, zone.pivot_index, zone.confirmed_at_ms, True)
            )
    return tuple(updated)


def nearest_zones(zones: tuple[Zone, ...], close: float) -> tuple[float | None, float | None]:
    """Nearest unbroken support and resistance around ``close``."""

    supports = [zone.price for zone in zones if zone.kind == "support" and not zone.broken and zone.price <= close]
    resistances = [
        zone.price for zone in zones if zone.kind == "resistance" and not zone.broken and zone.price >= close
    ]
    support = max(supports) if supports else None
    resistance = min(resistances) if resistances else None
    return support, resistance
