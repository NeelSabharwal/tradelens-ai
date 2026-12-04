"""Deterministic long/flat backtests on one symbol's hourly bars."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

METRIC_KEYS = (
    "n_hours",
    "cum_return",
    "cagr",
    "sharpe",
    "max_drawdown",
    "turnover",
    "turnover_per_year",
    "exposure",
    "n_trades",
    "win_rate",
    "avg_trade",
    "costs_paid",
)


@dataclass(frozen=True)
class BacktestResult:
    returns: pd.Series
    positions: pd.Series
    metrics: dict[str, float | int]


def cost_rate(bps: float) -> float:
    """Convert basis points to a per-side cost per unit of turnover."""
    return float(bps) / 10_000


def positions(signal: pd.Series) -> pd.Series:
    """Apply each close-of-bar signal on the following bar."""
    return signal.astype(float).shift(1, fill_value=0.0)


def bar_returns(close: pd.Series) -> pd.Series:
    """Compute simple returns, assigning zero when either close is missing."""
    previous_close = close.shift(1)
    return (close / previous_close - 1.0).where(close.notna() & previous_close.notna(), 0.0)


def _bar_turnover(w: pd.Series) -> pd.Series:
    w = w.astype(float)
    return (w - w.shift(1, fill_value=0.0)).abs()


def strategy_returns(w: pd.Series, ret: pd.Series, cost: float) -> pd.Series:
    """Apply position weights and deduct turnover costs from a flat start."""
    return w * ret - cost * _bar_turnover(w)


def metrics(R: pd.Series, w: pd.Series, cost: float, hours_per_year: float) -> dict[str, float | int]:
    """Summarize hourly returns and trades, including each completed trade's exit bar."""
    returns = R.to_numpy(dtype=float)
    n_hours = len(returns)
    gross_returns = 1.0 + returns
    equity = np.cumprod(np.concatenate(([1.0], gross_returns)))
    peak = np.maximum.accumulate(equity)
    turnover = float(_bar_turnover(w).sum())

    sharpe = 0.0
    if n_hours >= 2 and np.any(returns != returns[0]):
        std = returns.std(ddof=1)
        if std != 0.0:
            sharpe = float(returns.mean() / std * np.sqrt(hours_per_year))

    held = w.ne(0).to_numpy(dtype=bool)
    boundaries = np.flatnonzero(np.diff(held, prepend=False, append=False))
    # Each stop index is the exit bar, or the end of the series for an open trade.
    trade_returns = np.array(
        [gross_returns[start : stop + 1].prod() - 1.0 for start, stop in boundaries.reshape(-1, 2)]
    )
    n_trades = len(trade_returns)

    cagr = turnover_per_year = exposure = float("nan")
    if n_hours:
        with np.errstate(over="ignore"):
            cagr = float(equity[-1] ** (hours_per_year / n_hours) - 1.0)
        turnover_per_year = float(turnover * hours_per_year / n_hours)
        exposure = float(held.mean())

    return {
        "n_hours": n_hours,
        "cum_return": float(equity[-1] - 1.0),
        "cagr": cagr,
        "sharpe": sharpe,
        "max_drawdown": float(np.max(1.0 - equity / peak)),
        "turnover": turnover,
        "turnover_per_year": turnover_per_year,
        "exposure": exposure,
        "n_trades": n_trades,
        "win_rate": float((trade_returns > 0.0).mean()) if n_trades else float("nan"),
        "avg_trade": float(trade_returns.mean()) if n_trades else float("nan"),
        "costs_paid": float(cost * turnover),
    }


def run_backtest(df: pd.DataFrame, signal: pd.Series, split: str, cost_bps: float, cfg: dict) -> BacktestResult:
    """Evaluate one split using full-history prices and signals for the first bar."""
    if not signal.index.equals(df.index):
        raise ValueError("signal index must match df.index")
    split_rows = df["split"].eq(split)
    if not split_rows.any():
        raise ValueError(f"No rows for split {split!r}")

    w = positions(signal).loc[split_rows]
    ret = bar_returns(df["close"]).loc[split_rows]
    cost = cost_rate(cost_bps)
    returns = strategy_returns(w, ret, cost)
    return BacktestResult(returns, w, metrics(returns, w, cost, cfg["project"]["hours_per_year"]))
