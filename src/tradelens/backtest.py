"""Deterministic long/flat backtests on one symbol's hourly bars."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tradelens import guard
from tradelens.data import HOUR_MS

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


def sharpe(R: np.ndarray, hours_per_year: float) -> float:
    """Annualize Sharpe using sample standard deviation and a zero risk-free rate."""
    if len(R) < 2 or not np.any(R != R[0]):
        return 0.0
    std = R.std(ddof=1)
    if std == 0.0:
        return 0.0
    return float(R.mean() / std * np.sqrt(hours_per_year))


def metrics(R: pd.Series, w: pd.Series, cost: float, hours_per_year: float) -> dict[str, float | int]:
    """Summarize hourly returns and trades, including each completed trade's exit bar."""
    returns = R.to_numpy(dtype=float)
    n_hours = len(returns)
    gross_returns = 1.0 + returns
    equity = np.cumprod(np.concatenate(([1.0], gross_returns)))
    peak = np.maximum.accumulate(equity)
    turnover = float(_bar_turnover(w).sum())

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
        "sharpe": sharpe(returns, hours_per_year),
        "max_drawdown": float(np.max(1.0 - equity / peak)),
        "turnover": turnover,
        "turnover_per_year": turnover_per_year,
        "exposure": exposure,
        "n_trades": n_trades,
        "win_rate": float((trade_returns > 0.0).mean()) if n_trades else float("nan"),
        "avg_trade": float(trade_returns.mean()) if n_trades else float("nan"),
        "costs_paid": float(cost * turnover),
    }


def validate_bars(df: pd.DataFrame) -> None:
    """Require one symbol and strictly increasing, consecutive hourly bar times."""
    if "symbol" not in df or df["symbol"].hasnans or df["symbol"].nunique() != 1:
        raise ValueError("df must contain exactly one symbol")
    if "open_time" not in df:
        raise ValueError("df must contain open_time")
    open_time = df["open_time"]
    if not open_time.is_monotonic_increasing or not open_time.is_unique:
        raise ValueError("df open_time must be strictly increasing")
    if not open_time.diff().iloc[1:].eq(HOUR_MS).all():
        raise ValueError("df open_time must have consecutive hourly bars")


def split_mask(df: pd.DataFrame, split: str) -> pd.Series:
    """Select the rows of a nonempty split."""
    split_rows = df["split"].eq(split)
    if not split_rows.any():
        raise ValueError(f"No rows for split {split!r}")
    return split_rows


def evaluate_split_positions(
    w: pd.Series, ret: pd.Series, cost_bps: float, cfg: dict
) -> BacktestResult:
    """Evaluate aligned split positions and bar returns from a flat start."""
    cost = cost_rate(cost_bps)
    returns = strategy_returns(w, ret, cost)
    return BacktestResult(returns, w, metrics(returns, w, cost, cfg["project"]["hours_per_year"]))


def run_backtest(df: pd.DataFrame, signal: pd.Series, split: str, cost_bps: float, cfg: dict) -> BacktestResult:
    """Evaluate one split using full-history prices and signals for the first bar."""
    guard.check_split(split)
    validate_bars(df)
    if not signal.index.equals(df.index):
        raise ValueError("signal index must match df.index")
    split_rows = split_mask(df, split)
    w = positions(signal).loc[split_rows]
    ret = bar_returns(df["close"]).loc[split_rows]
    return evaluate_split_positions(w, ret, cost_bps, cfg)
