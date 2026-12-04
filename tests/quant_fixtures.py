"""Synthetic hourly series for M2 tests (no real data)."""

from __future__ import annotations

import numpy as np
import pandas as pd

HOUR_MS = 3_600_000
T0_MS = 1_609_459_200_000  # 2021-01-01 00:00 UTC


def toy_frame(close, high=None, low=None, missing=None, symbol: str = "BTCUSDT", t0_ms: int = T0_MS) -> pd.DataFrame:
    """One-symbol frame with the processed-kline columns the quant code reads."""
    close = np.asarray(close, dtype=float)
    n = len(close)
    high = close + 1.0 if high is None else np.asarray(high, dtype=float)
    low = close - 1.0 if low is None else np.asarray(low, dtype=float)
    missing = np.zeros(n, dtype=bool) if missing is None else np.asarray(missing, dtype=bool)
    df = pd.DataFrame(
        {
            "symbol": symbol,
            "open_time": t0_ms + np.arange(n, dtype="int64") * HOUR_MS,
            "open": close,
            "high": high,
            "low": low,
            "close": close,
            "volume": 10.0,
            "quote_asset_volume": close * 10.0,
            "missing": missing,
            "split": "train",
        }
    )
    for col in ("open", "high", "low", "close", "volume", "quote_asset_volume"):
        df.loc[missing, col] = np.nan
    return df


def random_walk(n: int = 900, seed: int = 7, missing_at=(150, 151, 420, 700)) -> pd.DataFrame:
    """Geometric random walk with a few missing hours (NaN prices, missing=True)."""
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    high = close * (1 + rng.uniform(0, 0.005, n))
    low = close * (1 - rng.uniform(0, 0.005, n))
    missing = np.zeros(n, dtype=bool)
    missing[[i for i in missing_at if i < n]] = True
    return toy_frame(close, high, low, missing)


def poison_after(df: pd.DataFrame, t: int) -> pd.DataFrame:
    """Replace every price/volume after row t with NaN (AC2.2)."""
    out = df.copy()
    cols = ["open", "high", "low", "close", "volume", "quote_asset_volume"]
    out.loc[out.index > t, cols] = np.nan
    return out
