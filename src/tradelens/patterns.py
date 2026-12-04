"""Long-only pattern signals decided at the close of each bar."""

import numpy as np
import pandas as pd

from tradelens import features


def p1_sma_cross(df: pd.DataFrame, n_fast: int, n_slow: int) -> pd.Series:
    """Go long when the fast moving average is above the slow one."""
    close = df["close"]
    unavailable = features.window_unavailable(df["missing"], lookback("p1_sma_cross", {"n_slow": n_slow}))
    above_slow = features.sma(close, n_fast) > features.sma(close, n_slow)
    return (above_slow & ~unavailable).astype("int64")


def p2_zscore(df: pd.DataFrame, n: int, k: float, max_hold: int) -> pd.Series:
    """Enter below -k and exit on mean reversion or at the time stop."""
    scores = features.zscore(df["close"], n).to_numpy()
    unavailable = features.window_unavailable(df["missing"], lookback("p2_zscore", {"n": n})).to_numpy()
    states = np.zeros(len(df), dtype="int64")
    entry_bar = None
    for bar, (score, blocked) in enumerate(zip(scores, unavailable, strict=True)):
        if blocked:
            entry_bar = None
        elif entry_bar is not None:
            if score >= 0 or bar - entry_bar >= max_hold:
                entry_bar = None
        elif score < -k:
            entry_bar = bar
        states[bar] = entry_bar is not None
    return pd.Series(states, index=df.index)


def p3_exit_window(n: int) -> int:
    """Return the number of prior bars in the Donchian exit channel."""
    return n // 2


def p3_donchian(df: pd.DataFrame, n: int) -> pd.Series:
    """Enter above the prior high channel and exit below the prior low channel."""
    close = df["close"]
    upper = features.donchian_high(df["high"], n)
    lower = features.donchian_low(df["low"], p3_exit_window(n))
    entries = close.gt(upper).to_numpy(dtype=bool, na_value=False)
    exits = close.lt(lower).to_numpy(dtype=bool, na_value=False)
    unavailable = features.window_unavailable(df["missing"], lookback("p3_donchian", {"n": n})).to_numpy()
    states = np.zeros(len(df), dtype="int64")
    in_position = False
    for bar, (enter, leave, blocked) in enumerate(zip(entries, exits, unavailable, strict=True)):
        if blocked:
            in_position = False
        elif in_position:
            in_position = not leave
        else:
            in_position = enter
        states[bar] = in_position
    return pd.Series(states, index=df.index)


def lookback(name: str, params: dict) -> int:
    """Return the required trailing window, including the decision bar."""
    if name == "p1_sma_cross":
        return params["n_slow"]
    if name == "p2_zscore":
        return params["n"]
    if name == "p3_donchian":
        return params["n"] + 1
    raise ValueError(f"Unknown pattern: {name}")


def signal(df: pd.DataFrame, name: str, params: dict, cfg: dict) -> pd.Series:
    """Compute the named pattern's desired position for each bar."""
    if name == "p1_sma_cross":
        return p1_sma_cross(df, **params)
    if name == "p2_zscore":
        return p2_zscore(df, **params, max_hold=cfg["patterns"][name]["max_hold"])
    if name == "p3_donchian":
        return p3_donchian(df, **params)
    raise ValueError(f"Unknown pattern: {name}")


def grid(cfg: dict) -> list[tuple[str, dict]]:
    """List configured parameter combinations in canonical pattern order."""
    order = ("p1_sma_cross", "p2_zscore", "p3_donchian")
    pattern_settings = cfg["patterns"]
    for name in pattern_settings:
        if name not in order:
            raise ValueError(f"Unknown pattern: {name}")

    combinations = []
    for name in order:
        if name not in pattern_settings:
            continue
        settings = pattern_settings[name]
        if name == "p1_sma_cross":
            combinations.extend((name, {"n_fast": fast, "n_slow": slow}) for fast, slow in settings["grid"])
        elif name == "p2_zscore":
            combinations.extend((name, {"n": n, "k": k}) for n in settings["grid_n"] for k in settings["grid_k"])
        elif name == "p3_donchian":
            combinations.extend((name, {"n": n}) for n in settings["grid_n"])
    return combinations


def params_id(params: dict) -> str:
    """Format the parameter mapping in insertion order."""
    return ",".join(f"{key}={value}" for key, value in params.items())
