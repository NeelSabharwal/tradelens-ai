"""Backward-looking features for one symbol's hourly bars."""

import numpy as np
import pandas as pd


def log_returns(close: pd.Series) -> pd.Series:
    """Return log price ratios for consecutive bars."""
    close = close.astype("float64")
    return np.log(close / close.shift(1))


def sma(x: pd.Series, n: int) -> pd.Series:
    """Return the mean of the last n values, including the current bar."""
    return x.rolling(n, min_periods=n).mean()


def rolling_std(x: pd.Series, n: int) -> pd.Series:
    """Return the population standard deviation of the last n values."""
    return x.rolling(n, min_periods=n).std(ddof=0)


def zscore(close: pd.Series, n: int) -> pd.Series:
    """Standardize the current close using the last n closes."""
    sd = rolling_std(close, n)
    return (close.astype("float64") - sma(close, n)) / sd.where(sd.ne(0))


def donchian_high(high: pd.Series, n: int) -> pd.Series:
    """Return the highest price over the n bars strictly before this one."""
    return high.shift(1).rolling(n, min_periods=n).max()


def donchian_low(low: pd.Series, m: int) -> pd.Series:
    """Return the lowest price over the m bars strictly before this one."""
    return low.shift(1).rolling(m, min_periods=m).min()


def window_unavailable(missing: pd.Series, n: int) -> pd.Series:
    """Flag incomplete trailing windows and windows containing missing bars."""
    return missing.rolling(n, min_periods=n).max().ne(0)


def compute_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compute configured features in the input's chronological row order."""
    if df["symbol"].nunique() > 1:
        raise ValueError("compute_features requires a single symbol")
    if not df["open_time"].is_monotonic_increasing:
        raise ValueError("compute_features requires rows sorted by open_time")

    patterns = cfg["patterns"]
    zscore_windows = patterns["p2_zscore"]["grid_n"]
    sma_windows = set(zscore_windows)
    sma_windows.update(n for pair in patterns["p1_sma_cross"]["grid"] for n in pair)

    close = df["close"]
    columns = {"log_ret": log_returns(close)}
    for n in sorted(sma_windows):
        columns[f"sma_{n}"] = sma(close, n)
    for n in zscore_windows:
        columns[f"z_{n}"] = zscore(close, n)
    for n in patterns["p3_donchian"]["grid_n"]:
        m = n // 2
        columns[f"dc_high_{n}"] = donchian_high(df["high"], n)
        columns[f"dc_low_{m}"] = donchian_low(df["low"], m)

    return pd.DataFrame(columns, index=df.index, dtype="float64")
