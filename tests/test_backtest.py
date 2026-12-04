"""T2.4 / AC2.3, AC2.6 — next-bar positions, costs and metrics on hand-computed toy series."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.quant_fixtures import toy_frame
from tradelens import backtest
from tradelens.config import load_config

CFG = load_config()
HPY = 8760


def test_cost_rate_from_bps():
    assert backtest.cost_rate(12) == pytest.approx(0.0012)
    assert backtest.cost_rate(0) == 0.0


def test_positions_apply_to_next_bar():
    s = pd.Series([1, 0, 1, 1, 0])
    w = backtest.positions(s)
    assert w.tolist() == [0.0, 1.0, 0.0, 1.0, 1.0]
    assert (w.index == s.index).all()


def test_bar_returns_simple_and_zero_on_missing():
    close = pd.Series([100.0, np.nan, 110.0, 121.0])
    r = backtest.bar_returns(close)
    np.testing.assert_allclose(r.to_numpy(), [0.0, 0.0, 0.0, 0.1])


def test_strategy_returns_formula():
    """R_t = w_t·ret_t − c·|w_t − w_{t−1}|, starting flat."""
    w = pd.Series([0.0, 1.0, 1.0, 0.0, 0.0])
    ret = pd.Series([0.0, 0.1, -0.1, 0.0, 0.1])
    R = backtest.strategy_returns(w, ret, 0.01)
    np.testing.assert_allclose(R.to_numpy(), [0.0, 0.09, -0.1, -0.01, 0.0])


def test_signal_at_t_never_earns_bar_t_return():
    """AC2.3: a signal raised at the close of a big up bar does not earn that bar."""
    close = [100, 100, 150, 150, 150]
    df = toy_frame(close)
    s = pd.Series([0, 0, 1, 0, 0], index=df.index)  # "knows" at close of bar 2
    res = backtest.run_backtest(df, s, "train", 0, CFG)
    assert res.returns.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    peek = pd.Series([0, 1, 0, 0, 0], index=df.index)  # decided at close of bar 1 -> holds bar 2
    res2 = backtest.run_backtest(df, peek, "train", 0, CFG)
    assert res2.returns.iloc[2] == pytest.approx(0.5)


def _toy_result():
    R = pd.Series([0.0, 0.09, -0.1, -0.01, 0.0])
    w = pd.Series([0.0, 1.0, 1.0, 0.0, 0.0])
    return R, w


def test_metrics_known_values():
    R, w = _toy_result()
    m = backtest.metrics(R, w, cost=0.01, hours_per_year=HPY)
    assert set(m) == set(backtest.METRIC_KEYS)
    cum = 1.09 * 0.9 * 0.99 - 1
    assert m["n_hours"] == 5
    assert m["cum_return"] == pytest.approx(cum)
    assert m["cagr"] == pytest.approx((1 + cum) ** (HPY / 5) - 1)
    r = R.to_numpy()
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(HPY))
    assert m["max_drawdown"] == pytest.approx(1 - (1.09 * 0.9 * 0.99) / 1.09)
    assert m["turnover"] == pytest.approx(2.0)
    assert m["turnover_per_year"] == pytest.approx(2.0 * HPY / 5)
    assert m["exposure"] == pytest.approx(0.4)
    assert m["n_trades"] == 1
    assert m["win_rate"] == pytest.approx(0.0)
    assert m["avg_trade"] == pytest.approx(cum)  # trade includes its exit cost on bar 3
    assert m["costs_paid"] == pytest.approx(0.02)


def test_metrics_two_trades_last_one_open():
    R = pd.Series([0.0, 0.05, 0.0, 0.02, 0.03])
    w = pd.Series([0.0, 1.0, 0.0, 1.0, 1.0])
    m = backtest.metrics(R, w, cost=0.0, hours_per_year=HPY)
    assert m["n_trades"] == 2
    assert m["win_rate"] == pytest.approx(1.0)
    assert m["avg_trade"] == pytest.approx((0.05 + (1.02 * 1.03 - 1)) / 2)


def test_drawdown_counts_from_initial_equity():
    R = pd.Series([-0.1, 0.05])
    m = backtest.metrics(R, pd.Series([1.0, 1.0]), cost=0.0, hours_per_year=HPY)
    assert m["max_drawdown"] == pytest.approx(0.1)


def test_flat_series_metrics():
    R = pd.Series(np.zeros(10))
    m = backtest.metrics(R, pd.Series(np.zeros(10)), cost=0.0012, hours_per_year=HPY)
    assert m["sharpe"] == 0.0
    assert m["cum_return"] == 0.0 and m["max_drawdown"] == 0.0
    assert m["n_trades"] == 0 and m["exposure"] == 0.0
    assert np.isnan(m["win_rate"]) and np.isnan(m["avg_trade"])


def test_known_sharpe_on_alternating_series():
    R = pd.Series([0.01, -0.005] * 50)
    m = backtest.metrics(R, pd.Series(np.ones(100)), cost=0.0, hours_per_year=HPY)
    r = R.to_numpy()
    assert m["sharpe"] == pytest.approx(0.0025 / r.std(ddof=1) * np.sqrt(HPY))


def test_run_backtest_split_starts_flat_and_returns_split_rows_only():
    close = [100, 101, 102, 103, 104, 105]
    df = toy_frame(close)
    df["split"] = ["train"] * 3 + ["val"] * 3
    s = pd.Series(1, index=df.index)
    res = backtest.run_backtest(df, s, "val", 12, CFG)
    assert list(res.returns.index) == [3, 4, 5]
    assert res.positions.tolist() == [1.0, 1.0, 1.0]
    # first val bar: holds bar 3 (decided at close of bar 2) and pays the entry cost
    assert res.returns.iloc[0] == pytest.approx(103 / 102 - 1 - 0.0012)
    assert res.returns.iloc[1] == pytest.approx(104 / 103 - 1)
    assert res.metrics["costs_paid"] == pytest.approx(0.0012)
    assert res.metrics["n_hours"] == 3


def test_run_backtest_missing_bar_returns_zero_not_filled():
    missing = np.array([False, False, True, False, False])
    df = toy_frame([100, 110, 120, 130, 143], missing=missing)
    s = pd.Series(1, index=df.index)
    res = backtest.run_backtest(df, s, "train", 0, CFG)
    np.testing.assert_allclose(res.returns.to_numpy(), [0.0, 0.1, 0.0, 0.0, 0.1])


def test_run_backtest_rejects_misaligned_signal():
    df = toy_frame([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        backtest.run_backtest(df, pd.Series([1, 1], index=[0, 1]), "train", 0, CFG)


def test_run_backtest_rejects_empty_split():
    df = toy_frame([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        backtest.run_backtest(df, pd.Series(0, index=df.index), "val", 0, CFG)
