"""Buy-and-hold, flat and matched random-timing baselines."""

import numpy as np
import pandas as pd

from tradelens import backtest, guard
from tradelens.backtest import BacktestResult


def _split_bar_returns(df: pd.DataFrame, split: str) -> pd.Series:
    backtest.validate_bars(df)
    split_rows = backtest.split_mask(df, split)
    return backtest.bar_returns(df["close"]).loc[split_rows]


def buy_and_hold(df: pd.DataFrame, split: str, cost_bps: float, cfg: dict) -> BacktestResult:
    """Hold every split bar, paying the entry cost on the first bar."""
    guard.check_split(split)
    ret = _split_bar_returns(df, split)
    w = pd.Series(1.0, index=ret.index)
    return backtest.evaluate_split_positions(w, ret, cost_bps, cfg)


def flat(df: pd.DataFrame, split: str, cost_bps: float, cfg: dict) -> BacktestResult:
    """Remain flat throughout the split."""
    guard.check_split(split)
    return backtest.run_backtest(df, pd.Series(0.0, index=df.index), split, cost_bps, cfg)


def random_positions(
    n_hours: int,
    n_trades: int,
    exposure_hours: int,
    rng: np.random.Generator,
    end_held: bool | None = None,
) -> np.ndarray:
    """Draw uniformly given trades, exposure, and an optional final-bar state."""
    flat_hours = n_hours - exposure_hours
    min_flat_hours = max(0, n_trades - 1) + (end_held is False)
    if (
        n_trades < 0
        or exposure_hours < n_trades
        or flat_hours < min_flat_hours
        or (n_trades == 0 and (exposure_hours != 0 or end_held is True))
    ):
        raise ValueError("Impossible combination of hours, trades, exposure and final-bar state")

    w = np.zeros(n_hours, dtype=float)
    if n_trades == 0:
        return w

    # Cuts between held bars give a uniform composition into positive run lengths.
    held_cuts = np.sort(rng.choice(exposure_hours - 1, n_trades - 1, replace=False)) + 1
    held_before_run = np.concatenate(([0], held_cuts))
    held_through_run = np.concatenate((held_cuts, [exposure_hours]))

    # Each separator counts the flat bars before its run. Distinct separators
    # guarantee at least one flat bar between runs and allow empty edge gaps.
    if end_held is True:
        # All flat bars precede the final run, fixing the last separator.
        earlier_separators = np.sort(rng.choice(flat_hours, n_trades - 1, replace=False))
        flat_before_run = np.concatenate((earlier_separators, [flat_hours]))
    else:
        # Omit the final separator slot when a trailing flat bar is required.
        flat_slots = flat_hours if end_held is False else flat_hours + 1
        flat_before_run = np.sort(rng.choice(flat_slots, n_trades, replace=False))
    for start, stop in zip(held_before_run + flat_before_run, held_through_run + flat_before_run, strict=True):
        w[start:stop] = 1.0
    return w


def sharpe_percentile(sharpe: float, random_sharpes: np.ndarray) -> float:
    """Return the percentage of random Sharpes below the strategy, with half credit for ties."""
    random_sharpes = np.asarray(random_sharpes)
    if random_sharpes.size == 0:
        raise ValueError("At least one random Sharpe is required")
    below = np.count_nonzero(random_sharpes < sharpe)
    tied = np.count_nonzero(random_sharpes == sharpe)
    return 100.0 * (below + 0.5 * tied) / random_sharpes.size


def random_timing(
    df: pd.DataFrame,
    strategy: BacktestResult,
    split: str,
    cost_bps: float,
    cfg: dict,
    n_series: int | None = None,
    seed: int | None = None,
) -> dict:
    """Compare Sharpe to random series matched on split trades, exposure, and final state."""
    guard.check_split(split)
    settings = cfg["backtest"]["random_timing"]
    n_series = settings["n_series"] if n_series is None else n_series
    seed = settings["seed"] if seed is None else seed
    if n_series <= 0:
        raise ValueError("n_series must be positive")

    split_returns = _split_bar_returns(df, split)
    if not strategy.positions.index.equals(split_returns.index):
        raise ValueError("strategy positions must match the split rows")
    ret = split_returns.to_numpy(dtype=float)
    n_trades = int(strategy.metrics["n_trades"])
    exposure_hours = int(strategy.positions.ne(0).sum())
    end_held = bool(strategy.positions.iloc[-1] != 0)
    cost = backtest.cost_rate(cost_bps)
    hours_per_year = cfg["project"]["hours_per_year"]
    strategy_returns = backtest.strategy_returns(strategy.positions, split_returns, cost)
    strategy_sharpe = backtest.sharpe(strategy_returns.to_numpy(dtype=float), hours_per_year)
    rng = np.random.default_rng(seed)

    sharpes = np.empty(n_series, dtype=float)
    for i in range(n_series):
        w = random_positions(len(ret), n_trades, exposure_hours, rng, end_held=end_held)
        # Evaluate all bars in NumPy, charging turnover from flat on the first bar.
        returns = w * ret - cost * np.abs(np.diff(w, prepend=0.0))
        sharpes[i] = backtest.sharpe(returns, hours_per_year)

    return {
        "sharpe": strategy_sharpe,
        "sharpes": sharpes,
        "percentile": sharpe_percentile(strategy_sharpe, sharpes),
        "n_series": n_series,
        "seed": seed,
        "n_trades": n_trades,
        "exposure_hours": exposure_hours,
    }
