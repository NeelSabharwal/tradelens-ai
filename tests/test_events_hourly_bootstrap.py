"""Owner Q2 (5 Dec 2026), option B — event-study bootstrap in 24-hour blocks of the hourly forward-return series.

Null: the real event positions (same n, same spacing) evaluated on a circular 24-hour block bootstrap of the split's
valid hourly forward returns. p = (1 + #{|pseudo excess| >= |observed excess|}) / (R + 1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.quant_fixtures import toy_frame
from tradelens import events
from tradelens.config import load_config

CFG = load_config()


def test_config_states_the_block_unit_is_hours():
    boot = CFG["event_study"]["bootstrap"]
    assert boot["unit"] == "hours" and boot["block"] == 24 and boot["n_resamples"] == 2000


def test_constant_series_is_never_significant():
    series = np.full(500, 0.01)
    p = events.hourly_block_bootstrap_pvalue(series, [10, 60, 110], block=24, n_resamples=200, seed=42)
    assert p == pytest.approx(1.0)


def test_events_on_a_large_jump_are_significant():
    rng = np.random.default_rng(0)
    series = rng.normal(0, 0.01, 2000)
    positions = list(range(5, 2000, 50))
    series[positions] += 0.5
    p = events.hourly_block_bootstrap_pvalue(series, positions, block=24, n_resamples=500, seed=42)
    # pseudo-events land on a jump only by chance, so almost no resample reaches the observed excess
    assert p < 0.01


def test_deterministic_for_a_seed_and_in_unit_interval():
    rng = np.random.default_rng(1)
    series = rng.normal(0, 0.01, 1000)
    positions = list(range(3, 1000, 40))
    a = events.hourly_block_bootstrap_pvalue(series, positions, block=24, n_resamples=300, seed=42)
    b = events.hourly_block_bootstrap_pvalue(series, positions, block=24, n_resamples=300, seed=42)
    assert a == b and 0 < a <= 1


def test_resamples_are_whole_24_hour_blocks():
    """With a series that is constant inside each 24-hour block, every resampled block is one of the originals."""
    levels = np.repeat(np.arange(20, dtype=float), 24)  # 20 blocks of 24 equal values
    seen = events._hourly_block_resample(levels, block=24, rng=np.random.default_rng(3))
    assert len(seen) == len(levels)
    # circular blocks may start mid-block, so each 24-hour slice holds at most two distinct levels
    for start in range(0, len(seen), 24):
        assert len(set(seen[start : start + 24])) <= 2


def test_event_study_uses_the_hourly_null(monkeypatch):
    calls = []

    def spy(series, positions, block, n_resamples, seed):
        calls.append((len(series), list(positions), block, n_resamples, seed))
        return 0.5

    monkeypatch.setattr(events, "hourly_block_bootstrap_pvalue", spy)
    n, every = 2000, 40
    rng = np.random.default_rng(2)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df = toy_frame(close)
    sig = np.zeros(n, dtype=int)
    sig[5::every] = 1
    rows = {r["h"]: r for r in events.event_study(df, pd.Series(sig, index=df.index), "train", CFG)}
    assert rows[1]["boot_pvalue"] == 0.5
    by_h = {}
    for length, positions, block, resamples, seed in calls:
        assert block == 24 and resamples == 2000 and seed == 42
        assert positions == sorted(positions) and max(positions) < length
        by_h[length] = positions
    # h = 1: the valid in-split forward series has n - 1 values, and every onset is an event
    assert n - 1 in by_h and len(by_h[n - 1]) == rows[1]["n"]
