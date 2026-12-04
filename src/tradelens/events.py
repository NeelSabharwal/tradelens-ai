"""Event studies for pattern onsets in one symbol's hourly bars."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from tradelens import guard
from tradelens.backtest import validate_bars

EVENT_KEYS = (
    "h",
    "n",
    "mean",
    "median",
    "hit_rate",
    "uncond_mean",
    "excess_mean",
    "nw_pvalue",
    "boot_pvalue",
    "too_few",
)


def onsets(signal: pd.Series) -> pd.Series:
    """Mark each transition from zero to one, with an initial previous state of zero."""
    previous_was_zero = signal.eq(0).shift(1, fill_value=True)
    return (signal.eq(1) & previous_was_zero).fillna(False).astype(bool)


def forward_log_returns(close: pd.Series, h: int) -> pd.Series:
    """Measure h-bar outcomes for windows with a price at every row."""
    close = close.astype("float64")
    window_size = h + 1
    valid_window = close.notna().rolling(window_size).sum().shift(-h).eq(window_size)
    return np.log(close.shift(-h) / close).where(valid_window)


def non_overlapping(positions: list[int], h: int) -> list[int]:
    """Greedily retain chronological positions spaced at least h rows apart."""
    kept = []
    for position in positions:
        if not kept or position - kept[-1] >= h:
            kept.append(position)
    return kept


def block_bootstrap_pvalue(x: np.ndarray, block: int, n_resamples: int, seed: int) -> float:
    """Test for a zero mean using centered circular block-bootstrap samples."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if not n:
        return float("nan")

    observed_mean = x.mean()
    centered = x - observed_mean
    block_size = min(block, n)
    blocks_per_sample = (n + block_size - 1) // block_size
    offsets = np.arange(block_size)
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(n_resamples):
        starts = rng.integers(n, size=blocks_per_sample)
        indices = ((starts[:, None] + offsets) % n).ravel()[:n]
        if abs(centered[indices].mean()) >= abs(observed_mean):
            extreme += 1
    return (1 + extreme) / (n_resamples + 1)


def event_study(df: pd.DataFrame, signal: pd.Series, split: str, cfg: dict) -> list[dict]:
    """Summarize in-split forward returns and test excess returns at each horizon."""
    guard.check_split(split)
    validate_bars(df)
    if not signal.index.equals(df.index):
        raise ValueError("signal index must match df.index")
    settings = cfg["event_study"]
    in_split = df["split"].eq(split)
    candidates = onsets(signal).to_numpy() & in_split.to_numpy()
    rows = []
    for horizon in settings["horizons"]:
        h = int(horizon)
        window_size = h + 1
        in_split_window = in_split.rolling(window_size).sum().shift(-h).eq(window_size)
        forward = forward_log_returns(df["close"], h).where(in_split_window).to_numpy()
        valid = ~np.isnan(forward)
        event_positions = non_overlapping(np.flatnonzero(candidates & valid).tolist(), h)
        event_returns = forward[event_positions]
        n = len(event_positions)
        nan = float("nan")
        uncond_mean = float(forward[valid].mean()) if valid.any() else nan
        excess = event_returns - uncond_mean
        too_few = bool(n < settings["min_events"])

        nw_pvalue = boot_pvalue = nan
        if n and not too_few:
            fit = sm.OLS(excess, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": h}, use_t=True)
            nw_pvalue = float(fit.pvalues[0])
            boot_pvalue = block_bootstrap_pvalue(excess, **settings["bootstrap"])

        rows.append(
            {
                "h": h,
                "n": n,
                "mean": float(event_returns.mean()) if n else nan,
                "median": float(np.median(event_returns)) if n else nan,
                "hit_rate": float((event_returns > 0).mean()) if n else nan,
                "uncond_mean": uncond_mean,
                "excess_mean": float(excess.mean()) if n else nan,
                "nw_pvalue": nw_pvalue,
                "boot_pvalue": boot_pvalue,
                "too_few": too_few,
            }
        )
    return rows
