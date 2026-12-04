"""T2.6 / AC2.8 — event study: onsets, in-split forward returns, non-overlap, NW and bootstrap p-values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from tests.quant_fixtures import toy_frame
from tradelens import events
from tradelens.config import load_config

CFG = load_config()


def test_onsets():
    s = pd.Series([1, 1, 0, 1, 0, 0, 1])
    assert events.onsets(s).tolist() == [True, False, False, True, False, False, True]


def test_forward_log_returns_never_bridge_missing():
    close = pd.Series([100.0, 110.0, 121.0, np.nan, 130.0])
    f1 = events.forward_log_returns(close, 1)
    np.testing.assert_allclose(f1.to_numpy(), [np.log(1.1), np.log(1.1), np.nan, np.nan, np.nan], equal_nan=True)
    f2 = events.forward_log_returns(close, 2)
    np.testing.assert_allclose(f2.to_numpy(), [np.log(1.21), np.nan, np.nan, np.nan, np.nan], equal_nan=True)


def test_non_overlapping():
    assert events.non_overlapping([0, 1, 2, 5, 6, 10], 4) == [0, 5, 10]
    assert events.non_overlapping([0, 1, 2], 1) == [0, 1, 2]
    assert events.non_overlapping([], 4) == []


def _periodic(n=1000, every=10, jump=0.02, seed=3):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 0.002, n)
    sig = np.zeros(n, dtype=int)
    sig[5::every] = 1
    steps[6::every] += jump  # the bar after each onset jumps
    close = 100 * np.exp(np.cumsum(steps))
    df = toy_frame(close)
    return df, pd.Series(sig, index=df.index)


def test_event_study_rows_and_columns():
    df, s = _periodic()
    rows = events.event_study(df, s, "train", CFG)
    assert [r["h"] for r in rows] == CFG["event_study"]["horizons"]
    for r in rows:
        assert set(r) == set(events.EVENT_KEYS)


def test_event_study_values_match_manual_h1():
    df, s = _periodic()
    r = {row["h"]: row for row in events.event_study(df, s, "train", CFG)}[1]
    f = np.log(df["close"].shift(-1) / df["close"])
    idx = np.flatnonzero(s.to_numpy() == 1)
    idx = idx[~np.isnan(f.to_numpy()[idx])]
    x = f.to_numpy()[idx]
    assert r["n"] == len(x) == 100 - 0  # every onset has a next bar inside the split except none here
    assert r["mean"] == pytest.approx(x.mean())
    assert r["median"] == pytest.approx(np.median(x))
    assert r["hit_rate"] == pytest.approx((x > 0).mean())
    uncond = np.nanmean(f.to_numpy())
    assert r["uncond_mean"] == pytest.approx(uncond)
    assert r["excess_mean"] == pytest.approx(x.mean() - uncond)
    fit = sm.OLS(x - uncond, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": 1}, use_t=True)
    assert r["nw_pvalue"] == pytest.approx(float(fit.pvalues[0]))
    assert r["nw_pvalue"] < 0.01 and r["boot_pvalue"] < 0.01
    assert r["too_few"] is False


def test_non_overlap_applied_per_horizon():
    df, s = _periodic(every=10)
    rows = {r["h"]: r for r in events.event_study(df, s, "train", CFG)}
    # onsets 10 bars apart: h=24 keeps every 3rd onset (0, 30, 60, ...) minus the tail without 24 forward bars
    assert rows[24]["n"] < rows[4]["n"] <= 100
    assert rows[24]["n"] == len(range(5, 1000 - 24, 30))


def test_forward_window_never_crosses_split_end():
    """A val onset whose h-bar window would reach test rows is dropped, not evaluated on 2025 prices."""
    n = 60
    close = np.full(n, 100.0)
    close[50:] = 1000.0  # huge jump inside the next split
    df = toy_frame(close)
    df["split"] = ["val"] * 48 + ["test"] * 12
    s = pd.Series(0, index=df.index)
    s.iloc[[10, 46]] = 1  # onset 46: h=4 window reaches row 50 (test)
    rows = {r["h"]: r for r in events.event_study(df, s, "val", CFG)}
    assert rows[4]["n"] == 1
    assert rows[4]["mean"] == pytest.approx(0.0)
    assert rows[1]["n"] == 2  # onset 46 + 1 = row 47, still val
    assert rows[24]["n"] == 1


def test_onsets_restricted_to_split_rows():
    df, s = _periodic(n=200)
    df["split"] = ["train"] * 100 + ["val"] * 100
    rows = {r["h"]: r for r in events.event_study(df, s, "val", CFG)}
    assert rows[1]["n"] == 10


def test_too_few_events_flag_and_nan_pvalues():
    df, s = _periodic(n=200)  # 20 onsets
    rows = events.event_study(df, s, "train", CFG)
    for r in rows:
        assert r["n"] < CFG["event_study"]["min_events"]
        assert r["too_few"] is True
        assert np.isnan(r["nw_pvalue"]) and np.isnan(r["boot_pvalue"])


def test_no_events():
    df = toy_frame(np.linspace(100, 110, 100))
    rows = events.event_study(df, pd.Series(0, index=df.index), "train", CFG)
    assert all(r["n"] == 0 and np.isnan(r["mean"]) for r in rows)


def test_block_bootstrap_pvalue_properties():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 200)
    p_null = events.block_bootstrap_pvalue(noise - noise.mean(), block=24, n_resamples=2000, seed=42)
    assert p_null > 0.5  # exactly-zero mean is never significant
    p_strong = events.block_bootstrap_pvalue(noise + 1.0, block=24, n_resamples=2000, seed=42)
    assert p_strong == pytest.approx(1 / 2001)
    again = events.block_bootstrap_pvalue(noise + 0.1, block=24, n_resamples=2000, seed=42)
    assert again == events.block_bootstrap_pvalue(noise + 0.1, block=24, n_resamples=2000, seed=42)
    assert 0 < again <= 1
