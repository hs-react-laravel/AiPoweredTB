"""Cash, one open position, and the round trip recorded when it goes flat."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Position:
    side: str
    qty: float
    entry_qty: float
    entry_price: float
    stop: float
    target: float
    partial_price: float | None
    partial_qty: float
    opened_ms: int
    signal_time_ms: int
    risk_per_unit: float
    gross: float = 0.0
    fees: float = 0.0
    funding: float = 0.0
    exit_notional: float = 0.0
    exit_qty: float = 0.0
    exit_reason: str = ""
    exit_time_ms: int = 0


@dataclass
class Account:
    cash: float
    position: Position | None = None
    halted: bool = False
    trades: list[dict] = field(default_factory=list)

    def equity(self, mark: float) -> float:
        position = self.position
        if position is None:
            return self.cash
        if position.side == "long":
            return self.cash + position.qty * mark
        return self.cash - position.qty * mark


def signed_qty(position: Position | None) -> float:
    if position is None:
        return 0.0
    if position.side == "long":
        return position.qty
    return -position.qty


def apply_entry(
    account: Account,
    *,
    side: str,
    qty: float,
    price: float,
    fee: float,
    stop: float,
    target: float,
    partial_price: float | None,
    partial_qty: float,
    opened_ms: int,
    signal_time_ms: int,
    risk_per_unit: float,
) -> None:
    if side == "long":
        account.cash -= qty * price + fee
    else:
        account.cash += qty * price - fee
    account.position = Position(
        side=side,
        qty=qty,
        entry_qty=qty,
        entry_price=price,
        stop=stop,
        target=target,
        partial_price=partial_price,
        partial_qty=partial_qty,
        opened_ms=opened_ms,
        signal_time_ms=signal_time_ms,
        risk_per_unit=risk_per_unit,
        fees=fee,
    )


def apply_exit(
    account: Account,
    *,
    qty: float,
    price: float,
    fee: float,
    reason: str,
    time_ms: int,
) -> float:
    """Close ``qty`` at ``price``. Returns the quantity actually closed."""

    position = account.position
    if position is None or qty <= 0:
        return 0.0
    take = min(qty, position.qty)
    if position.side == "long":
        account.cash += take * price - fee
        gross = (price - position.entry_price) * take
    else:
        account.cash -= take * price + fee
        gross = (position.entry_price - price) * take
    position.gross += gross
    position.fees += fee
    position.exit_notional += price * take
    position.exit_qty += take
    position.qty -= take
    position.exit_reason = reason
    position.exit_time_ms = time_ms
    if reason == "partial":
        position.partial_qty = 0.0
        position.partial_price = None
    if position.qty <= 1e-12:
        account.trades.append(_trade(position))
        account.position = None
    return take


def apply_funding(account: Account, cashflow: float) -> None:
    position = account.position
    if position is None or cashflow == 0.0:
        return
    account.cash += cashflow
    position.funding += cashflow


def _trade(position: Position) -> dict:
    risk_cash = position.entry_qty * position.risk_per_unit
    net = position.gross - position.fees + position.funding
    exit_price = position.exit_notional / position.exit_qty if position.exit_qty else position.entry_price
    return {
        "signal_time_ms": position.signal_time_ms,
        "entry_time_ms": position.opened_ms,
        "exit_time_ms": position.exit_time_ms,
        "side": position.side,
        "qty": position.entry_qty,
        "entry_price": position.entry_price,
        "exit_price": exit_price,
        "gross_pnl": position.gross,
        "fees": position.fees,
        "funding": position.funding,
        "net_pnl": net,
        "r_multiple": net / risk_cash if risk_cash else float("nan"),
        "exit_reason": position.exit_reason,
    }
