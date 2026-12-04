"""T2.2 / AC2.1–AC2.2 — backward-looking features, hand-computed values and leakage tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.quant_fixtures import poison_after, random_walk, toy_frame
from tradelens import features
from tradelens.config import load_config

CFG = load_config()


def test_log_returns_hand_computed():
    close = pd.Series([100.0, 110.0, np.nan, 121.0, 121.0])
    r = features.log_returns(close)
    assert np.isnan(r[0])
    assert r[1] == pytest.approx(np.log(1.1))
    assert np.isnan(r[2]) and np.isnan(r[3])  # never bridged across a missing price
    assert r[4] == 0.0


def test_sma_hand_computed_and_nan_window():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan, 6.0, 7.0])
    out = features.sma(s, 2)
    expected = [np.nan, 1.5, 2.5, 3.5, np.nan, np.nan, 6.5]
    np.testing.assert_allclose(out.to_numpy(), expected, equal_nan=True)


def test_rolling_std_is_population_sd():
    s = pd.Series([1.0, 3.0, 5.0])
    out = features.rolling_std(s, 3)
    assert out[2] == pytest.approx(np.std([1.0, 3.0, 5.0], ddof=0))


def test_zscore_hand_computed():
    s = pd.Series([1.0, 3.0, 5.0, 1.0])
    z = features.zscore(s, 3)
    # window [3, 5, 1]: mean 3, population sd sqrt(8/3)
    assert z[3] == pytest.approx((1.0 - 3.0) / np.sqrt(8 / 3))
    assert z[2] == pytest.approx((5.0 - 3.0) / np.sqrt(8 / 3))
    assert np.isnan(z[1])


def test_zscore_zero_sd_is_nan():
    z = features.zscore(pd.Series([2.0, 2.0, 2.0]), 3)
    assert np.isnan(z[2])


def test_donchian_excludes_current_bar():
    high = pd.Series([1.0, 5.0, 2.0, 3.0, 9.0])
    up = features.donchian_high(high, 2)
    # U_t = max(H_{t-2}, H_{t-1})
    np.testing.assert_allclose(up.to_numpy(), [np.nan, np.nan, 5.0, 5.0, 3.0], equal_nan=True)
    low = pd.Series([4.0, 1.0, 2.0, 3.0, 0.5])
    lo = features.donchian_low(low, 2)
    np.testing.assert_allclose(lo.to_numpy(), [np.nan, np.nan, 1.0, 1.0, 2.0], equal_nan=True)


def test_window_unavailable_flags_missing_and_short_history():
    missing = pd.Series([False, False, False, True, False, False, False])
    out = features.window_unavailable(missing, 3)
    # bars 0,1: fewer than 3 bars of history; bars 3,4,5 contain bar 3
    assert out.tolist() == [True, True, False, True, True, True, False]


def test_compute_features_columns_cover_config_grids():
    df = random_walk(400)
    out = features.compute_features(df, CFG)
    assert len(out) == len(df)
    assert (out.index == df.index).all()
    assert "log_ret" in out
    for n_fast, n_slow in CFG["patterns"]["p1_sma_cross"]["grid"]:
        assert f"sma_{n_fast}" in out and f"sma_{n_slow}" in out
    for n in CFG["patterns"]["p2_zscore"]["grid_n"]:
        assert f"z_{n}" in out
    for n in CFG["patterns"]["p3_donchian"]["grid_n"]:
        assert f"dc_high_{n}" in out and f"dc_low_{n // 2}" in out


def test_compute_features_rejects_multiple_symbols():
    df = pd.concat([toy_frame([1.0, 2.0]), toy_frame([1.0, 2.0], symbol="ETHUSDT")], ignore_index=True)
    with pytest.raises(ValueError):
        features.compute_features(df, CFG)


def _sample_ts(n_rows: int, k: int = 50, seed: int = 42) -> list[int]:
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(np.arange(10, n_rows - 1), size=k, replace=False).tolist())


def test_shifting_truncation_does_not_change_features():
    """AC2.1: features at ≤ t are identical on the full series and on the series cut at t (50 random t)."""
    df = random_walk(900)
    full = features.compute_features(df, CFG)
    for t in _sample_ts(len(df)):
        cut = features.compute_features(df.iloc[: t + 1].copy(), CFG)
        pd.testing.assert_frame_equal(cut, full.iloc[: t + 1], check_exact=True)


def test_future_poison_does_not_change_features():
    """AC2.2: NaN prices after t do not change any feature at ≤ t."""
    df = random_walk(900)
    full = features.compute_features(df, CFG)
    for t in _sample_ts(len(df), seed=43):
        poisoned = features.compute_features(poison_after(df, t), CFG)
        pd.testing.assert_frame_equal(poisoned.iloc[: t + 1], full.iloc[: t + 1], check_exact=True)
