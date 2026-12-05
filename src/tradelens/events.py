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
    """Test for a zero mean with the earlier 24-event block bootstrap, kept for comparison."""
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


def _hourly_block_resample(series: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    """Resample an hourly series in contiguous circular blocks."""
    length = len(series)
    if not length:
        return series.copy()

    block = min(block, length)
    starts = rng.integers(length, size=(length + block - 1) // block)
    indices = ((starts[:, None] + np.arange(block)) % length).ravel()[:length]
    return series[indices]


def hourly_block_bootstrap_pvalue(
    series: np.ndarray, positions: list[int] | np.ndarray, block: int, n_resamples: int, seed: int
) -> float:
    """Test event excess returns at fixed positions in resampled hourly returns."""
    if not len(series) or not len(positions):
        return float("nan")
    # Means over different numbers of identical floats can round differently.
    if np.all(series == series[0]):
        return 1.0

    uncond = series.mean()
    observed = series[positions].mean() - uncond
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(n_resamples):
        pseudo = _hourly_block_resample(series, block, rng)
        stat = pseudo[positions].mean() - pseudo.mean()
        if abs(stat) >= abs(observed):
            extreme += 1
    return (1 + extreme) / (n_resamples + 1)


def event_study(df: pd.DataFrame, signal: pd.Series, split: str, cfg: dict) -> list[dict]:
    """Summarize in-split forward returns and test excess returns at each horizon.

    The bootstrap null holds event positions fixed and resamples the split's valid
    hourly forward returns in circular blocks.
    """
    guard.check_split(split)
    validate_bars(df)
    if not signal.index.equals(df.index):
        raise ValueError("signal index must match df.index")
    settings = cfg["event_study"]
    bootstrap = settings["bootstrap"]
    if bootstrap.get("unit", "hours") != "hours":
        raise ValueError("event_study.bootstrap.unit must be 'hours'")
    in_split = df["split"].eq(split)
    candidates = onsets(signal).to_numpy() & in_split.to_numpy()
    rows = []
    for horizon in settings["horizons"]:
        h = int(horizon)
        window_size = h + 1
        in_split_window = in_split.rolling(window_size).sum().shift(-h).eq(window_size)
        forward = forward_log_returns(df["close"], h).where(in_split_window).to_numpy()
        valid = ~np.isnan(forward)
        series = forward[valid]
        event_positions = non_overlapping(np.flatnonzero(candidates & valid).tolist(), h)
        event_returns = forward[event_positions]
        n = len(event_positions)
        nan = float("nan")
        uncond_mean = float(series.mean()) if series.size else nan
        excess = event_returns - uncond_mean
        too_few = bool(n < settings["min_events"])

        nw_pvalue = boot_pvalue = nan
        if n and not too_few:
            fit = sm.OLS(excess, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": h}, use_t=True)
            nw_pvalue = float(fit.pvalues[0])
            compact_positions = np.cumsum(valid)[event_positions] - 1
            boot_pvalue = hourly_block_bootstrap_pvalue(
                series,
                compact_positions,
                block=bootstrap["block"],
                n_resamples=bootstrap["n_resamples"],
                seed=bootstrap["seed"],
            )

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
