"""T2.5 / AC2.7 — buy-and-hold, flat, random-timing baselines and the Sharpe percentile."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.quant_fixtures import random_walk, toy_frame
from tradelens import backtest, baselines
from tradelens.config import load_config

CFG = load_config()


def _runs(w: np.ndarray) -> int:
    w = np.asarray(w)
    return int(((w[1:] == 1) & (w[:-1] == 0)).sum() + (w[0] == 1))


def test_buy_and_hold_pays_entry_once():
    df = toy_frame([100, 110, 121, 133.1])
    res = baselines.buy_and_hold(df, "train", 12, CFG)
    assert res.positions.tolist() == [1.0, 1.0, 1.0, 1.0]
    np.testing.assert_allclose(res.returns.to_numpy(), [-0.0012, 0.1, 0.1, 0.1])
    assert res.metrics["n_trades"] == 1
    assert res.metrics["costs_paid"] == pytest.approx(0.0012)


def test_flat_is_zero():
    df = toy_frame([100, 110, 121])
    res = baselines.flat(df, "train", 12, CFG)
    assert res.returns.tolist() == [0.0, 0.0, 0.0]
    assert res.metrics["sharpe"] == 0.0 and res.metrics["exposure"] == 0.0


@pytest.mark.parametrize("n_hours,n_trades,exposure", [(100, 5, 30), (50, 1, 50), (40, 20, 20), (10, 0, 0), (30, 3, 3)])
def test_random_positions_match_trades_and_exposure(n_hours, n_trades, exposure):
    rng = np.random.default_rng(42)
    for _ in range(50):
        w = baselines.random_positions(n_hours, n_trades, exposure, rng)
        assert w.shape == (n_hours,)
        assert set(np.unique(w)) <= {0.0, 1.0}
        assert int(w.sum()) == exposure
        assert _runs(w) == n_trades


def test_random_positions_reject_impossible():
    rng = np.random.default_rng(42)
    with pytest.raises(ValueError):
        baselines.random_positions(10, 6, 6, rng)  # 6 runs of 1 need ≥ 5 flat gaps in 4 flat hours
    with pytest.raises(ValueError):
        baselines.random_positions(10, 3, 2, rng)  # fewer exposed hours than trades


def test_random_positions_vary_and_are_seeded():
    a = baselines.random_positions(200, 10, 60, np.random.default_rng(42))
    b = baselines.random_positions(200, 10, 60, np.random.default_rng(42))
    c = baselines.random_positions(200, 10, 60, np.random.default_rng(43))
    assert (a == b).all() and not (a == c).all()


def test_random_runs_can_touch_both_ends():
    rng = np.random.default_rng(0)
    starts, ends = 0, 0
    for _ in range(500):
        w = baselines.random_positions(20, 2, 10, rng)
        starts += w[0] == 1
        ends += w[-1] == 1
    assert starts > 0 and ends > 0


def test_sharpe_percentile():
    rnd = np.array([0.0, 1.0, 2.0, 3.0])
    assert baselines.sharpe_percentile(2.5, rnd) == pytest.approx(75.0)
    assert baselines.sharpe_percentile(2.0, rnd) == pytest.approx(62.5)  # ties count half
    assert baselines.sharpe_percentile(-1.0, rnd) == 0.0
    assert baselines.sharpe_percentile(9.0, rnd) == 100.0


def test_sharpe_helper_matches_metrics():
    R = pd.Series([0.01, -0.02, 0.005, 0.0])
    m = backtest.metrics(R, pd.Series(np.ones(4)), cost=0.0, hours_per_year=8760)
    assert backtest.sharpe(R.to_numpy(), 8760) == pytest.approx(m["sharpe"])


def test_random_timing_oracle_strategy_ranks_high():
    """A strategy holding exactly the up-bars beats nearly every random series with the same trades/exposure."""
    rng = np.random.default_rng(1)
    steps = rng.choice([-0.01, 0.01], size=400)
    close = 100 * np.cumprod(1 + steps)
    df = toy_frame(close)
    ret = backtest.bar_returns(df["close"])
    oracle = (ret.shift(-1) > 0).astype(int)  # test-only cheat: knows the next bar
    res = backtest.run_backtest(df, oracle, "train", 0, CFG)
    out = baselines.random_timing(df, res, "train", 0, CFG, n_series=200, seed=42)
    assert out["n_series"] == 200
    assert out["sharpes"].shape == (200,)
    assert out["percentile"] > 99.0
    assert out["n_trades"] == res.metrics["n_trades"]
    assert out["exposure_hours"] == int(res.positions.sum())


def test_random_timing_reproducible_and_reads_config_defaults():
    df = random_walk(600)
    from tradelens import patterns

    s = patterns.signal(df, "p1_sma_cross", {"n_fast": 12, "n_slow": 48}, CFG)
    res = backtest.run_backtest(df, s, "train", 12, CFG)
    a = baselines.random_timing(df, res, "train", 12, CFG, n_series=50)
    b = baselines.random_timing(df, res, "train", 12, CFG, n_series=50)
    np.testing.assert_array_equal(a["sharpes"], b["sharpes"])
    assert 0.0 <= a["percentile"] <= 100.0
    assert a["seed"] == CFG["backtest"]["random_timing"]["seed"]
