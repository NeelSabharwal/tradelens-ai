"""T2.7 / AC2.9 — parameters chosen on validation Sharpe after base costs only; test rows are refused."""

from __future__ import annotations

import pandas as pd
import pytest

from tradelens import guard, selection
from tradelens.config import load_config

CFG = load_config()
BASE = CFG["backtest"]["base_cost_bps"]


def _table(rows):
    return pd.DataFrame(rows, columns=["pattern", "params_id", "grid_index", "symbol", "split", "cost_bps", "sharpe"])


def _rows():
    rows = []
    for sym in ("BTCUSDT", "ETHUSDT"):
        # val at base cost: params B best for BTC, A best for ETH
        rows += [
            ("p1_sma_cross", "A", 0, sym, "val", BASE, 0.5 if sym == "BTCUSDT" else 1.5),
            ("p1_sma_cross", "B", 1, sym, "val", BASE, 1.0),
            # train and other cost levels favour C strongly, and must be ignored
            ("p1_sma_cross", "C", 2, sym, "val", BASE, -1.0),
            ("p1_sma_cross", "C", 2, sym, "train", BASE, 9.0),
            ("p1_sma_cross", "C", 2, sym, "val", 0, 9.0),
            ("p3_donchian", "n=24", 0, sym, "val", BASE, 0.2),
            ("p3_donchian", "n=72", 1, sym, "val", BASE, 0.2),  # tie -> earlier grid index wins
        ]
    return rows


def test_selects_best_val_sharpe_at_base_cost():
    out = selection.select_params(_table(_rows()), CFG)
    got = {(r.pattern, r.symbol): r.params_id for r in out.itertuples()}
    assert got[("p1_sma_cross", "BTCUSDT")] == "B"
    assert got[("p1_sma_cross", "ETHUSDT")] == "A"
    assert got[("p3_donchian", "BTCUSDT")] == "n=24"
    assert list(out.columns) == ["pattern", "symbol", "params_id", "grid_index", "val_sharpe"]
    assert out.loc[(out.pattern == "p1_sma_cross") & (out.symbol == "ETHUSDT"), "val_sharpe"].item() == 1.5


def test_output_sorted_and_deterministic():
    a = selection.select_params(_table(_rows()), CFG)
    b = selection.select_params(_table(list(reversed(_rows()))), CFG)
    pd.testing.assert_frame_equal(a, b)
    assert list(zip(a.pattern, a.symbol, strict=True)) == sorted(zip(a.pattern, a.symbol, strict=True))


@pytest.mark.parametrize("frozen", [False, True])
def test_refuses_any_test_rows_even_after_freeze(monkeypatch, frozen):
    if frozen:
        monkeypatch.setenv("FREEZE", "1")
    rows = _rows() + [("p1_sma_cross", "C", 2, "BTCUSDT", "test", BASE, 99.0)]
    with pytest.raises(guard.SealedSplitError):
        selection.select_params(_table(rows), CFG)


def test_missing_val_rows_raise():
    rows = [r for r in _rows() if r[4] != "val"]
    with pytest.raises(ValueError):
        selection.select_params(_table(rows), CFG)


def test_nan_sharpe_never_selected():
    rows = [
        ("p1_sma_cross", "A", 0, "BTCUSDT", "val", BASE, float("nan")),
        ("p1_sma_cross", "B", 1, "BTCUSDT", "val", BASE, -0.3),
    ]
    out = selection.select_params(_table(rows), CFG)
    assert out.params_id.tolist() == ["B"]
