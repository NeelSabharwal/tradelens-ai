"""Q6 (5 Dec 2026): results cards carry cost sensitivity and the full P1 grid, so R1 and R5 can be answered from them.

Every pattern card shows, per symbol, the selected parameters at each cost level in the backtest table
(0/5/10/12/20 bps per side). The P1 card also lists every grid point at the card cost. Numbers still come
only from the tables (the existing every-number test in test_cards.py covers the new lines too).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from tests.test_cards import _sections, built  # noqa: F401  (fixture)
from tests.test_regimes import small  # noqa: F401  (fixture used by `built`)
from tradelens import cards


def _tables(cfg):
    res = Path(cfg["results"]["dir"])
    return pd.read_parquet(res / "backtests.parquet"), json.loads((res / "selection.json").read_text())


def _card(cfg, short, split="VAL"):
    return (Path(cfg["cards"]["dir"]) / f"TL-RESULTS-{short}-{split}.md").read_text()


def test_each_symbol_block_has_cost_sensitivity_at_every_cost(built):  # noqa: F811
    cfg, _ = built
    bt, sel = _tables(cfg)
    costs = sorted(int(c) for c in bt["cost_bps"].unique())
    assert len(costs) >= 2
    for row in sel["selected"]:
        block = _sections(_card(cfg, cards._PATTERNS[row["pattern"]]))[row["symbol"]]
        line = next(x for x in block.splitlines() if x.startswith("Cost sensitivity (selected params): "))
        for cost in costs:
            r = bt.loc[
                bt["pattern"].eq(row["pattern"])
                & bt["symbol"].eq(row["symbol"])
                & bt["params_id"].eq(row["params_id"])
                & bt["split"].eq("val")
                & bt["cost_bps"].eq(cost)
            ].iloc[0]
            assert f"{cost} bps: Sharpe {r['sharpe']:.2f}, cumulative return {r['cum_return'] * 100:.1f} %" in line


def test_p1_card_lists_the_full_grid_at_the_card_cost(built):  # noqa: F811
    cfg, _ = built
    bt, _ = _tables(cfg)
    cost = cfg["cards"]["cost_bps"]
    text = _card(cfg, "P1")
    assert f"Full parameter grid ({cost} bps per side):" in text
    rows = bt.loc[bt["pattern"].eq("p1_sma_cross") & bt["split"].eq("val") & bt["cost_bps"].eq(cost)]
    assert rows["params_id"].nunique() >= 2
    for r in rows.itertuples(index=False):
        expected = (
            f"{r.symbol} {r.params_id}: cumulative return {r.cum_return * 100:.1f} %, Sharpe {r.sharpe:.2f}, "
            f"max drawdown {r.max_drawdown * 100:.1f} %"
        )
        assert expected in text, expected


def test_only_the_p1_card_lists_a_grid(built):  # noqa: F811
    cfg, _ = built
    assert "Full parameter grid" not in _card(cfg, "P2")
    assert "Full parameter grid" not in _card(cfg, "P3")
    assert "Full parameter grid" not in _card(cfg, "REGIMES")
