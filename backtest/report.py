"""Equity curve, trade log, drawdown, exposure, and expectancy."""

from __future__ import annotations

import pandas as pd

EQUITY_COLUMNS = (
    "open_time_ms",
    "available_at_ms",
    "equity",
    "cash",
    "exposure",
    "drawdown",
    "position_qty",
)

TRADE_COLUMNS = (
    "signal_time_ms",
    "entry_time_ms",
    "exit_time_ms",
    "side",
    "qty",
    "entry_price",
    "exit_price",
    "gross_pnl",
    "fees",
    "funding",
    "net_pnl",
    "r_multiple",
    "exit_reason",
)

FILL_COLUMNS = (
    "time_ms",
    "side",
    "action",
    "qty",
    "price",
    "fee",
    "reason",
)


def equity_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(EQUITY_COLUMNS))
    for name in ("open_time_ms", "available_at_ms"):
        if name in frame.columns and not frame.empty:
            frame[name] = frame[name].astype("int64")
    return frame


def trade_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(TRADE_COLUMNS))


def fill_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(FILL_COLUMNS))


def summarize(
    equity: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    initial_equity: float,
    backtester: str,
    version: str,
    strategy: str,
    strategy_version: str,
    ambiguity: str,
) -> dict:
    """Expectancy is ``win_rate * avg_win + loss_rate * avg_loss``.

    Breakeven trades stay in the count and in the loss rate's complement,
    and they are in neither average. With no losses, the loss term is zero.
    """

    final = initial_equity if equity.empty else float(equity["equity"].iloc[-1])
    drawdown = equity["drawdown"] if not equity.empty else pd.Series(dtype="float64")
    exposure = equity["exposure"] if not equity.empty else pd.Series(dtype="float64")
    pnls = trades["net_pnl"] if not trades.empty else pd.Series(dtype="float64")
    rs = trades["r_multiple"] if not trades.empty else pd.Series(dtype="float64")
    count = int(len(trades))
    wins = pnls[pnls > 0] if count else pnls
    losses = pnls[pnls < 0] if count else pnls
    win_count = int(len(wins))
    loss_count = int(len(losses))
    avg_win = float(wins.mean()) if win_count else 0.0
    avg_loss = float(losses.mean()) if loss_count else 0.0
    win_rate = win_count / count if count else float("nan")
    loss_rate = loss_count / count if count else float("nan")
    if count:
        expectancy = win_rate * avg_win + loss_rate * avg_loss
        expectancy_r = float(rs.mean())
    else:
        expectancy = float("nan")
        expectancy_r = float("nan")
    fees = float(trades["fees"].sum()) if count else 0.0
    funding = float(trades["funding"].sum()) if count else 0.0
    return {
        "backtester": backtester,
        "version": version,
        "strategy": strategy,
        "strategy_version": strategy_version,
        "ambiguity": ambiguity,
        "initial_equity": float(initial_equity),
        "final_equity": final,
        "total_return": final / initial_equity - 1.0 if initial_equity else float("nan"),
        "max_drawdown": float(drawdown.min()) if not drawdown.empty else 0.0,
        "trade_count": count,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
        "expectancy_r": expectancy_r,
        "avg_exposure": float(exposure.abs().mean()) if not exposure.empty else 0.0,
        "fees": fees,
        "funding": funding,
        "bars": int(len(equity)),
    }
