"""Intrabar exits.

The open is observed, so a gap through a level fills at the open. Inside the
bar the path is not observed.

* ``worst`` — a stop inside the range is taken on the full remaining size.
* ``best`` — profit levels are taken first, and a stop fills only what is left.
* ``open_proximity`` — levels are taken from the one nearest the open. An
  equal distance takes the stop.

Profit levels sort so a partial is filled before the final target, which is
the only order in which price can reach the target without having traded the partial.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExitSlice:
    reason: str
    price: float
    qty: float


def plan_exits(
    *,
    side: str,
    qty: float,
    stop: float,
    target: float,
    partial_price: float | None,
    partial_qty: float,
    open_: float,
    high: float,
    low: float,
    ambiguity: str,
) -> list[ExitSlice]:
    slices: list[ExitSlice] = []
    remaining = qty
    partial_left = partial_qty if partial_price is not None else 0.0
    if _through_stop(side, open_, stop):
        return [ExitSlice("gap", open_, remaining)]
    if _through_target(side, open_, target):
        return [ExitSlice("gap", open_, remaining)]
    if partial_left > 0 and partial_price is not None and _through_partial(side, open_, partial_price):
        take = min(partial_left, remaining)
        slices.append(ExitSlice("partial", open_, take))
        remaining -= take
        partial_left = 0.0
        if remaining <= 1e-12:
            return slices

    in_stop = _in_range(stop, low, high)
    in_target = _in_range(target, low, high)
    in_partial = partial_left > 0 and partial_price is not None and _in_range(partial_price, low, high)
    if ambiguity == "worst" and in_stop:
        slices.append(ExitSlice("stop", stop, remaining))
        return slices
    if ambiguity == "open_proximity":
        levels: list[tuple[str, float, float]] = []
        if in_stop:
            levels.append(("stop", stop, remaining))
        if in_partial and partial_price is not None:
            levels.append(("partial", partial_price, partial_left))
        if in_target:
            levels.append(("target", target, remaining))
        levels.sort(key=lambda item: (abs(item[1] - open_), 0 if item[0] == "stop" else 1))
        slices.extend(ExitSlice(reason, price, slice_qty) for reason, price, slice_qty in levels)
        return slices

    profit = _profit_levels(side, remaining, partial_price, partial_left, in_partial, target, in_target)
    slices.extend(profit)
    profit_flattens = any(item.reason == "target" for item in profit)
    if ambiguity == "best" and in_stop and not profit_flattens:
        slices.append(ExitSlice("stop", stop, remaining))
    return slices


def _profit_levels(
    side: str,
    remaining: float,
    partial_price: float | None,
    partial_left: float,
    in_partial: bool,
    target: float,
    in_target: bool,
) -> list[ExitSlice]:
    levels: list[tuple[str, float, float]] = []
    if in_partial and partial_price is not None:
        levels.append(("partial", partial_price, partial_left))
    if in_target:
        levels.append(("target", target, remaining))
    if side == "long":
        levels.sort(key=lambda item: item[1])
    else:
        levels.sort(key=lambda item: -item[1])
    return [ExitSlice(reason, price, slice_qty) for reason, price, slice_qty in levels]


def _through_stop(side: str, open_: float, stop: float) -> bool:
    if side == "long":
        return open_ <= stop
    return open_ >= stop


def _through_target(side: str, open_: float, target: float) -> bool:
    if side == "long":
        return open_ >= target
    return open_ <= target


def _through_partial(side: str, open_: float, partial: float) -> bool:
    if side == "long":
        return open_ >= partial
    return open_ <= partial


def _in_range(price: float, low: float, high: float) -> bool:
    return low <= price <= high
