"""SmartBS Backtester v1.

Each closed bar is handled in one order. Pending entries fill at the open.
The same bar may then gap or trade into a stop, a partial, or a target.
Funding is charged only if the position is still open at the close and the
bar contains a funding instant. The strategy sees that close and may emit a
signal, which becomes an order for the next open. A signal cannot fill on
the bar that produced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from backtest.candles import prepare_candles
from backtest.costs import CostModel, commission, execution_price, funding_times, mark_price
from backtest.errors import BacktestError
from backtest.events import (
    Bar,
    ExpireEvent,
    FillEvent,
    FundingEvent,
    MarketEvent,
    OrderEvent,
    Signal,
    SignalEvent,
)
from backtest.execution import plan_exits
from backtest.portfolio import Account, apply_entry, apply_exit, apply_funding, signed_qty
from backtest.report import equity_frame, fill_frame, summarize, trade_frame

BACKTESTER_NAME = "SmartBS Backtester v1"
BACKTESTER_VERSION = "1.0.0"


@dataclass
class BacktestResult:
    version: str
    events: list
    equity: pd.DataFrame
    trades: pd.DataFrame
    fills: pd.DataFrame
    summary: dict


@dataclass
class _Pending:
    signal: Signal
    signal_time_ms: int


@dataclass
class Backtester:
    """Run one strategy over a closed-candle series."""

    strategy: object
    costs: CostModel = field(default_factory=CostModel)
    initial_equity: float = 10_000.0
    risk_fraction: float = 0.01

    def run(self, candles: pd.DataFrame) -> BacktestResult:
        self.costs.validate()
        if self.initial_equity <= 0:
            raise BacktestError("initial_equity must be positive")
        if not 0 < self.risk_fraction <= 1:
            raise BacktestError("risk_fraction must be in (0, 1]")
        if not hasattr(self.strategy, "bind") or not hasattr(self.strategy, "on_close"):
            raise BacktestError("strategy must provide bind(candles) and on_close(index, bar)")

        bars = prepare_candles(candles)
        self.strategy.bind(_ordered_frame(bars))
        account = Account(cash=float(self.initial_equity))
        pending: _Pending | None = None
        events: list = []
        fills: list[dict] = []
        curve: list[dict] = []
        peak = float(self.initial_equity)

        for index, bar in enumerate(bars):
            pending = self._fill_pending(account, bar, pending, events, fills)
            self._exit_position(account, bar, events, fills)
            self._fund(account, bar, events)
            if account.position is not None and account.equity(mark_price(bar.close, account.position.side, self.costs)) <= 0:
                self._flatten(account, bar, "ruin", events, fills)
            equity = self._equity(account, bar.close)
            if equity <= 0:
                account.halted = True
            if equity > peak:
                peak = equity
            drawdown = equity / peak - 1.0 if peak > 0 else 0.0
            exposure = 0.0 if equity <= 0 else signed_qty(account.position) * bar.close / equity
            curve.append(
                {
                    "open_time_ms": bar.open_time_ms,
                    "available_at_ms": bar.available_at_ms,
                    "equity": equity,
                    "cash": account.cash,
                    "exposure": exposure,
                    "drawdown": drawdown,
                    "position_qty": signed_qty(account.position),
                }
            )
            events.append(
                MarketEvent(
                    bar.available_at_ms,
                    bar.open_time_ms,
                    bar.open,
                    bar.high,
                    bar.low,
                    bar.close,
                )
            )
            if pending is None and account.position is None and not account.halted:
                pending = self._signal(index, bar, events)

        if pending is not None and bars:
            events.append(ExpireEvent(bars[-1].available_at_ms, pending.signal.side))

        equity_df = equity_frame(curve)
        trades = trade_frame(account.trades)
        summary = summarize(
            equity_df,
            trades,
            initial_equity=float(self.initial_equity),
            backtester=BACKTESTER_NAME,
            version=BACKTESTER_VERSION,
            strategy=str(getattr(self.strategy, "name", type(self.strategy).__name__)),
            strategy_version=str(getattr(self.strategy, "version", "")),
            ambiguity=self.costs.ambiguity,
        )
        if account.position is not None:
            summary["funding"] += account.position.funding
            summary["fees"] += account.position.fees
        return BacktestResult(
            version=BACKTESTER_VERSION,
            events=events,
            equity=equity_df,
            trades=trades,
            fills=fill_frame(fills),
            summary=summary,
        )

    def _fill_pending(
        self,
        account: Account,
        bar: Bar,
        pending: _Pending | None,
        events: list,
        fills: list[dict],
    ) -> _Pending | None:
        if pending is None or account.halted or account.cash <= 0:
            return pending if account.cash > 0 and not account.halted else None
        signal = pending.signal
        price = execution_price(bar.open, signal.side, "entry", self.costs)
        distance = signal.stop_distance
        qty = account.cash * self.risk_fraction / distance
        if qty <= 0:
            return None
        fee = commission(qty, price, self.costs)
        if signal.side == "long":
            stop = price - distance
            target = price + distance * signal.target_r
            partial_price = price + distance * signal.partial_r
        else:
            stop = price + distance
            target = price - distance * signal.target_r
            partial_price = price - distance * signal.partial_r
        use_partial = signal.partial_fraction > 0 and 0 < signal.partial_r < signal.target_r
        apply_entry(
            account,
            side=signal.side,
            qty=qty,
            price=price,
            fee=fee,
            stop=stop,
            target=target,
            partial_price=partial_price if use_partial else None,
            partial_qty=qty * signal.partial_fraction if use_partial else 0.0,
            opened_ms=bar.open_time_ms,
            signal_time_ms=pending.signal_time_ms,
            risk_per_unit=distance,
        )
        self._record_fill(events, fills, bar.open_time_ms, signal.side, "entry", qty, price, fee, "entry")
        return None

    def _exit_position(self, account: Account, bar: Bar, events: list, fills: list[dict]) -> None:
        position = account.position
        if position is None:
            return
        slices = plan_exits(
            side=position.side,
            qty=position.qty,
            stop=position.stop,
            target=position.target,
            partial_price=position.partial_price,
            partial_qty=position.partial_qty,
            open_=bar.open,
            high=bar.high,
            low=bar.low,
            ambiguity=self.costs.ambiguity,
        )
        left = position.qty
        for slice_ in slices:
            if account.position is None or left <= 1e-12:
                break
            take = min(slice_.qty, left)
            price = execution_price(slice_.price, position.side, "exit", self.costs)
            fee = commission(take, price, self.costs)
            time_ms = bar.open_time_ms if slice_.reason == "gap" or slice_.price == bar.open else bar.available_at_ms
            closed = apply_exit(
                account,
                qty=take,
                price=price,
                fee=fee,
                reason=slice_.reason,
                time_ms=time_ms,
            )
            if closed <= 0:
                continue
            self._record_fill(
                events,
                fills,
                time_ms,
                position.side,
                "exit",
                closed,
                price,
                fee,
                slice_.reason,
            )
            left -= closed

    def _flatten(self, account: Account, bar: Bar, reason: str, events: list, fills: list[dict]) -> None:
        position = account.position
        if position is None:
            return
        price = execution_price(bar.close, position.side, "exit", self.costs)
        fee = commission(position.qty, price, self.costs)
        closed = apply_exit(
            account,
            qty=position.qty,
            price=price,
            fee=fee,
            reason=reason,
            time_ms=bar.available_at_ms,
        )
        if closed > 0:
            self._record_fill(
                events,
                fills,
                bar.available_at_ms,
                position.side,
                "exit",
                closed,
                price,
                fee,
                reason,
            )

    def _fund(self, account: Account, bar: Bar, events: list) -> None:
        position = account.position
        if position is None or self.costs.funding_rate == 0.0:
            return
        instants = funding_times(bar.open_time_ms, bar.available_at_ms, self.costs.funding_interval_ms)
        if not instants:
            return
        notional = position.qty * bar.close
        cashflow = notional * self.costs.funding_rate
        if position.side == "long":
            cashflow = -cashflow
        cashflow *= len(instants)
        apply_funding(account, cashflow)
        events.append(FundingEvent(instants[-1], cashflow))

    def _signal(self, index: int, bar: Bar, events: list) -> _Pending | None:
        signal = self.strategy.on_close(index, bar)
        if signal is None:
            return None
        signal.validate()
        events.append(
            SignalEvent(
                bar.available_at_ms,
                signal.side,
                signal.stop_distance,
                signal.target_r,
                signal.name,
            )
        )
        events.append(OrderEvent(bar.available_at_ms, signal.side, signal.stop_distance))
        return _Pending(signal, bar.available_at_ms)

    def _equity(self, account: Account, close: float) -> float:
        position = account.position
        if position is None:
            return account.cash
        return account.equity(mark_price(close, position.side, self.costs))

    @staticmethod
    def _record_fill(
        events: list,
        fills: list[dict],
        time_ms: int,
        side: str,
        action: str,
        qty: float,
        price: float,
        fee: float,
        reason: str,
    ) -> None:
        events.append(FillEvent(time_ms, side, action, qty, price, fee, reason))
        fills.append(
            {
                "time_ms": time_ms,
                "side": side,
                "action": action,
                "qty": qty,
                "price": price,
                "fee": fee,
                "reason": reason,
            }
        )


def _ordered_frame(bars: list[Bar]) -> pd.DataFrame:
    """The series the strategy is allowed to see: validated, and ordered by open time."""

    return pd.DataFrame(
        {
            "open_time_ms": [bar.open_time_ms for bar in bars],
            "available_at_ms": [bar.available_at_ms for bar in bars],
            "open": [bar.open for bar in bars],
            "high": [bar.high for bar in bars],
            "low": [bar.low for bar in bars],
            "close": [bar.close for bar in bars],
        }
    )
