"""T2.3 / AC2.1, AC2.2, AC2.4, AC2.5 — patterns P1–P3 on hand-computed toy series, missing-bar rule, leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.quant_fixtures import poison_after, random_walk, toy_frame
from tradelens import features, patterns
from tradelens.config import load_config

CFG = load_config()


def _hl(close, spread=0.5):
    close = np.asarray(close, dtype=float)
    return dict(high=close + spread, low=close - spread)


# ---------- P1 SMA crossover ----------

def test_p1_hand_computed():
    df = toy_frame([1, 2, 3, 4, 3, 2, 1, 1])
    s = patterns.p1_sma_cross(df, n_fast=2, n_slow=3)
    assert s.tolist() == [0, 0, 1, 1, 1, 0, 0, 0]


def test_p1_missing_bar_forces_flat():
    missing = np.zeros(10, dtype=bool)
    missing[4] = True
    df = toy_frame(np.arange(1, 11), missing=missing)
    s = patterns.p1_sma_cross(df, n_fast=2, n_slow=3)
    assert s.tolist() == [0, 0, 1, 1, 0, 0, 0, 1, 1, 1]


# ---------- P2 z-score mean reversion ----------

P2_CLOSE = [10, 11, 10, 7, 9, 12, 12, 8, 8, 7.9, 7.8]


def test_p2_hand_computed_entry_exit_and_time_stop():
    df = toy_frame(P2_CLOSE)
    s = patterns.p2_zscore(df, n=3, k=1.0, max_hold=2)
    # t=3 enter (z=-1.37); t=4 exit z>=0; t=7 enter (z=-1.41); t=8 hold (z<0, held 1);
    # t=9 time stop after 2 bars held (no same-bar re-entry); t=10 re-enter (z=-1.22)
    assert s.tolist() == [0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1]


def test_p2_missing_bar_exits_open_position():
    missing = np.zeros(len(P2_CLOSE), dtype=bool)
    missing[8] = True
    df = toy_frame(P2_CLOSE, missing=missing)
    s = patterns.p2_zscore(df, n=3, k=1.0, max_hold=2)
    assert s.tolist()[:8] == [0, 0, 0, 1, 0, 0, 0, 1]
    assert s.tolist()[8:] == [0, 0, 0]


def test_p2_entry_is_strictly_below_minus_k():
    # window [1,3,?]: choose last value so z == -k exactly is not an entry
    s_close = [3.0, 3.0, 3.0, 1.0]
    z = features.zscore(pd.Series(s_close), 4).iloc[-1]
    df = toy_frame(s_close)
    assert patterns.p2_zscore(df, n=4, k=-z, max_hold=48).tolist()[-1] == 0


# ---------- P3 Donchian breakout ----------

P3_CLOSE = [10, 10, 11, 12, 11.4, 10, 13]


def test_p3_hand_computed_channel_excludes_current_bar():
    df = toy_frame(P3_CLOSE, **_hl(P3_CLOSE))
    s = patterns.p3_donchian(df, n=2)
    # U_t = max(H_{t-2}, H_{t-1}); exit when P_t < min(L_{t-1}) (m = 1)
    assert s.tolist() == [0, 0, 1, 1, 0, 0, 1]


def test_p3_missing_bar_forces_flat_and_resets():
    missing = np.zeros(len(P3_CLOSE), dtype=bool)
    missing[3] = True
    df = toy_frame(P3_CLOSE, missing=missing, **_hl(P3_CLOSE))
    s = patterns.p3_donchian(df, n=2)
    assert s.tolist() == [0, 0, 1, 0, 0, 0, 1]


def test_p3_exit_channel_is_half_n():
    assert patterns.p3_exit_window(168) == 84
    assert patterns.p3_exit_window(24) == 12


# ---------- grid, dispatch, generic rules ----------

def test_grid_matches_config_order():
    g = patterns.grid(CFG)
    names = [name for name, _ in g]
    assert names == ["p1_sma_cross"] * 4 + ["p2_zscore"] * 6 + ["p3_donchian"] * 3
    assert g[0][1] == {"n_fast": 12, "n_slow": 48}
    assert g[4][1] == {"n": 24, "k": 1.5}
    assert g[5][1] == {"n": 24, "k": 2.0}
    assert g[-1][1] == {"n": 168}


def test_params_id_is_stable_text():
    assert patterns.params_id({"n_fast": 12, "n_slow": 48}) == "n_fast=12,n_slow=48"
    assert patterns.params_id({"n": 24, "k": 1.5}) == "n=24,k=1.5"


def test_lookback_windows():
    assert patterns.lookback("p1_sma_cross", {"n_fast": 12, "n_slow": 48}) == 48
    assert patterns.lookback("p2_zscore", {"n": 72, "k": 2.0}) == 72
    assert patterns.lookback("p3_donchian", {"n": 24}) == 25  # n prior bars + bar t


def test_unknown_pattern_raises():
    with pytest.raises(ValueError):
        patterns.signal(toy_frame([1.0, 2.0]), "p9", {}, CFG)


@pytest.mark.parametrize("name,params", patterns.grid(CFG))
def test_signals_are_binary_and_flat_on_unavailable_windows(name, params):
    """AC2.5 for every grid combination on a random walk with gaps."""
    df = random_walk(900)
    s = patterns.signal(df, name, params, CFG)
    assert (s.index == df.index).all()
    assert set(np.unique(s.to_numpy())) <= {0, 1}
    bad = features.window_unavailable(df["missing"], patterns.lookback(name, params))
    assert (s[bad] == 0).all()
    assert s.sum() > 0  # the toy walk does trigger every pattern at least once


def _sample_ts(n_rows: int, k: int = 50, seed: int = 42) -> list[int]:
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(np.arange(10, n_rows - 1), size=k, replace=False).tolist())


@pytest.mark.parametrize("name,params", patterns.grid(CFG))
def test_signal_shifting_truncation(name, params):
    """AC2.1: signals at ≤ t equal on full and truncated series (50 random t)."""
    df = random_walk(900)
    full = patterns.signal(df, name, params, CFG)
    for t in _sample_ts(len(df)):
        cut = patterns.signal(df.iloc[: t + 1].copy(), name, params, CFG)
        pd.testing.assert_series_equal(cut, full.iloc[: t + 1])


@pytest.mark.parametrize("name,params", patterns.grid(CFG))
def test_signal_future_poison(name, params):
    """AC2.2: NaN prices after t do not change signals at ≤ t."""
    df = random_walk(900)
    full = patterns.signal(df, name, params, CFG)
    for t in _sample_ts(len(df), seed=43):
        poisoned = patterns.signal(poison_after(df, t), name, params, CFG)
        pd.testing.assert_series_equal(poisoned.iloc[: t + 1], full.iloc[: t + 1])
