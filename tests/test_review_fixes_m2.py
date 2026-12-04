"""Regression tests for the M2 adversarial review (round 1)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from tests.quant_fixtures import toy_frame
from tradelens import backtest, baselines, events, guard
from tradelens.config import load_config

CFG = load_config()


def _with_test_rows():
    df = toy_frame([100, 101, 102, 300, 301, 302])
    df["split"] = ["val"] * 3 + ["test"] * 3
    return df


# 1 (high): every split-aware entry point refuses test without FREEZE
@pytest.mark.parametrize(
    "call",
    [
        lambda df: backtest.run_backtest(df, pd.Series(1, index=df.index), "test", 0, CFG),
        lambda df: baselines.buy_and_hold(df, "test", 0, CFG),
        lambda df: baselines.flat(df, "test", 0, CFG),
        lambda df: events.event_study(df, pd.Series(1, index=df.index), "test", CFG),
    ],
)
def test_entry_points_refuse_test_split(call):
    with pytest.raises(guard.SealedSplitError):
        call(_with_test_rows())


def test_random_timing_refuses_test_split():
    df = _with_test_rows()
    res = backtest.run_backtest(df, pd.Series(1, index=df.index), "val", 0, CFG)
    with pytest.raises(guard.SealedSplitError):
        baselines.random_timing(df, res, "test", 0, CFG, n_series=5)


# 2: backtests refuse unsorted / multi-symbol frames
def test_run_backtest_requires_sorted_single_symbol():
    df = toy_frame([100.0, 200.0, 100.0])
    df["open_time"] = df["open_time"].to_numpy()[[1, 0, 2]]  # a later bar placed first
    with pytest.raises(ValueError):
        backtest.run_backtest(df, pd.Series(1, index=df.index), "train", 0, CFG)
    two = pd.concat([toy_frame([1.0, 2.0]), toy_frame([1.0, 2.0], symbol="ETHUSDT")], ignore_index=True)
    with pytest.raises(ValueError):
        backtest.run_backtest(two, pd.Series(1, index=two.index), "train", 0, CFG)


# 3: an event window must lie entirely inside the split
def test_event_window_must_be_entirely_in_split():
    df = toy_frame([100.0, 200.0, 100.0, 400.0, 400.0, 400.0])
    df["split"] = ["val", "val", "train", "val", "val", "val"]
    s = pd.Series([0, 1, 0, 0, 0, 0], index=df.index)
    cfg = copy.deepcopy(CFG)
    cfg["event_study"]["horizons"] = [2]
    row = events.event_study(df, s, "val", cfg)[0]
    assert row["n"] == 0


# 8: Newey-West p-value uses the Student t reference distribution
def test_nw_pvalue_uses_student_t():
    rng = np.random.default_rng(5)
    n, every = 40, 10
    steps = rng.normal(0, 0.01, n * every + 30)
    sig = np.zeros(len(steps), dtype=int)
    sig[5 : n * every : every] = 1
    steps[6 : n * every : every] += 0.004
    df = toy_frame(100 * np.exp(np.cumsum(steps)))
    row = {r["h"]: r for r in events.event_study(df, pd.Series(sig, index=df.index), "train", CFG)}[4]
    f = np.log(df["close"].shift(-4) / df["close"]).to_numpy()
    idx = np.flatnonzero(sig == 1)
    x = f[idx] - np.nanmean(f[:-4])
    fit = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": 4}, use_t=True)
    t = fit.params[0] / fit.bse[0]
    assert row["nw_pvalue"] == pytest.approx(2 * stats.t.sf(abs(t), len(x) - 1))


# 9: random timing compares at the requested cost, whatever cost the strategy result used
def test_random_timing_uses_requested_cost_for_strategy_sharpe():
    rng = np.random.default_rng(2)
    df = toy_frame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500))))
    s = pd.Series((np.arange(500) // 7) % 2, index=df.index)
    free = backtest.run_backtest(df, s, "train", 0, CFG)
    costly = backtest.run_backtest(df, s, "train", 50, CFG)
    a = baselines.random_timing(df, free, "train", 50, CFG, n_series=50)
    b = baselines.random_timing(df, costly, "train", 50, CFG, n_series=50)
    assert a["percentile"] == b["percentile"]
    assert a["sharpe"] == pytest.approx(costly.metrics["sharpe"])


# 5: selection runs on validation only
def test_selection_split_must_be_val():
    from tradelens import selection

    cfg = copy.deepcopy(CFG)
    cfg["backtest"]["selection_split"] = "train"
    table = pd.DataFrame(
        [("p1_sma_cross", "A", 0, "BTCUSDT", "train", 12, 1.0)],
        columns=["pattern", "params_id", "grid_index", "symbol", "split", "cost_bps", "sharpe"],
    )
    with pytest.raises(ValueError):
        selection.select_params(table, cfg)


# 4 + 5: manifest provenance does not depend on sealed rows; selection covers every pattern x symbol
def test_manifest_independent_of_test_prices_and_selection_complete(tmp_path):
    from tests.test_results import SYMBOLS, _small_cfg, _write_klines
    from tradelens import patterns, results

    cfg = _small_cfg(tmp_path)
    _write_klines(cfg)
    results.run_results(cfg)
    d = Path(cfg["results"]["dir"])
    clean = (d / "manifest.json").read_bytes()
    sel = json.loads((d / "selection.json").read_text())["selected"]
    expected = {(name, sym) for name, _ in patterns.grid(cfg) for sym in SYMBOLS}
    assert {(s["pattern"], s["symbol"]) for s in sel} == expected
    _write_klines(cfg, poison_test=True)
    results.run_results(cfg)
    assert (d / "manifest.json").read_bytes() == clean


# ---------------- round 2 ----------------

def test_loader_rejects_labels_that_disagree_with_dates(tmp_path):
    from tests.test_guard import _toy_klines

    # a 2024 (val-dated) bar labelled test must be rejected, not silently kept
    df = pd.read_parquet(_toy_klines(tmp_path / "k2.parquet"))
    last_val = df.index[df["split"] == "val"][-1]
    df.loc[last_val, "split"] = "test"
    df.to_parquet(tmp_path / "k2.parquet", index=False)
    with pytest.raises(ValueError):
        guard.load_klines(CFG, ["train", "val"], path=tmp_path / "k2.parquet")


def test_event_study_requires_aligned_sorted_hourly_bars():
    df = toy_frame([100.0, 200.0, 200.0, 200.0])
    s = pd.Series([1, 0, 0, 0], index=df.index)
    with pytest.raises(ValueError):
        events.event_study(df, s.iloc[::-1], "train", CFG)  # misaligned index order
    rev = df.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError):
        events.event_study(rev, pd.Series([0, 0, 0, 1], index=rev.index), "train", CFG)


def test_bars_must_be_consecutive_hours():
    df = toy_frame([100.0, 110.0, 220.0]).drop(index=1).reset_index(drop=True)  # a dropped hour
    with pytest.raises(ValueError):
        backtest.run_backtest(df, pd.Series(1, index=df.index), "train", 0, CFG)
    with pytest.raises(ValueError):
        events.event_study(df, pd.Series([1, 0], index=df.index), "train", CFG)


def test_random_positions_can_match_end_state():
    rng = np.random.default_rng(3)
    for _ in range(200):
        w = baselines.random_positions(30, 3, 9, rng, end_held=True)
        assert w[-1] == 1.0 and int(w.sum()) == 9
        w = baselines.random_positions(30, 3, 9, rng, end_held=False)
        assert w[-1] == 0.0 and int(w.sum()) == 9
    # impossible: all hours held but end_held=False
    with pytest.raises(ValueError):
        baselines.random_positions(4, 1, 4, rng, end_held=False)


def test_random_timing_matches_strategy_end_state():
    df = toy_frame(np.full(20, 100.0))
    s = pd.Series([0] * 18 + [1, 1], index=df.index)  # holds only the last hour, pays no exit fee
    res = backtest.run_backtest(df, s, "train", 12, CFG)
    out = baselines.random_timing(df, res, "train", 12, CFG)
    # every comparator also holds only the final hour -> identical Sharpe -> 50th percentile
    assert out["percentile"] == pytest.approx(50.0)


def test_grid_order_is_canonical_not_yaml_order():
    from tradelens import patterns

    cfg = copy.deepcopy(CFG)
    cfg["patterns"] = dict(reversed(list(cfg["patterns"].items())))
    assert patterns.grid(cfg) == patterns.grid(CFG)
