"""T5.5 / AC5.6, AC5.7 — TL-RESULTS cards written only from computed tables; forbidden wording."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.test_regimes import small  # noqa: F401  (fixture: tiny config + results + klines)
from tradelens import cards, guard, regimes
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
NUM = re.compile(r"(?<![A-Za-z\d.\-])-?\d+(?:\.\d+)?")


def _allowed_numbers(cfg) -> set[str]:
    """Every number a card may show, computed independently from the source tables and config."""
    allowed: set[str] = set()

    def add(v):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return
        if isinstance(v, (bool, np.bool_)):
            return
        if isinstance(v, (int, np.integer)) or float(v).is_integer():
            allowed.add(str(int(v)))
        v = float(v)
        allowed.update({f"{v:.2f}", f"{v * 100:.1f}", f"{v * 100:.2f}", f"{v * 10000:.1f}"})  # ratio, %, bps

    d = Path(cfg["results"]["dir"])
    tables = [pd.read_parquet(p) for p in d.glob("*.parquet")]
    tables += [pd.read_parquet(p) for p in Path(cfg["regimes"]["dir"]).glob("*.parquet")]
    for t in tables:
        for col in t.columns:
            if pd.api.types.is_numeric_dtype(t[col]):
                for v in t[col].dropna().unique():
                    add(v)
            elif pd.api.types.is_string_dtype(t[col]) or t[col].dtype == object:
                for s in t[col].dropna().astype(str).unique():
                    allowed.update(NUM.findall(s))  # e.g. params_id "n_fast=24,n_slow=96"
    for rng in cfg["splits"].values():
        for date in (rng["start"], rng["end"]):
            allowed.update(date.split("-"))
            allowed.add(date)
    allowed.add(str(cfg["cards"]["cost_bps"]))
    allowed.add(str(int(cfg["regimes"]["ci"]["level"] * 100)))
    return allowed


@pytest.fixture
def built(small):  # noqa: F811
    small["cards"]["dir"] = str(Path(small["regimes"]["dir"]).parent / "cards")
    regimes.run_regimes(small)
    out = cards.build_cards(small)
    return small, out


def test_cards_written_for_each_pattern_and_split(built):
    cfg, out = built
    d = Path(cfg["cards"]["dir"])
    names = sorted(p.name for p in d.glob("TL-RESULTS-*.md"))
    for pat in ("P1", "P2", "P3"):
        for split in ("TRAIN", "VAL"):
            assert f"TL-RESULTS-{pat}-{split}.md" in names
    assert "TL-RESULTS-REGIMES-VAL.md" in names
    assert not any("TEST" in n for n in names)
    assert set(out["cards"]) == {n[:-3] for n in names}


def test_every_number_in_a_card_comes_from_a_table(built):
    cfg, _ = built
    allowed = _allowed_numbers(cfg)
    for path in Path(cfg["cards"]["dir"]).glob("TL-RESULTS-*.md"):
        text = path.read_text(encoding="utf-8")
        bad = [tok for tok in NUM.findall(text) if tok not in allowed]
        assert not bad, f"{path.name}: numbers not in any source table: {bad[:10]}"


def test_cards_state_split_period_costs_baseline_and_n(built):
    cfg, _ = built
    for path in Path(cfg["cards"]["dir"]).glob("TL-RESULTS-*.md"):
        text = path.read_text(encoding="utf-8")
        first = text.splitlines()[0]
        assert first.startswith(f"[{path.stem}]"), first
        for label in ("Split:", "Period:", "Costs:", "Baseline:", "Hours:"):
            assert re.search(rf"^{label}", text, flags=re.M), (path.name, label)
        split = "val" if path.stem.endswith("-VAL") else "train"
        assert f"Split: {split}" in text
        rng = cfg["splits"][split]
        assert f"{rng['start']} to {rng['end']}" in text
        assert f"{cfg['cards']['cost_bps']} bps per side" in text


def test_cards_byte_identical_rerun(built):
    cfg, _ = built
    d = Path(cfg["cards"]["dir"])
    first = {p.name: p.read_bytes() for p in d.iterdir()}
    cards.build_cards(cfg)
    assert {p.name: p.read_bytes() for p in d.iterdir()} == first


def test_test_cards_need_freeze(built):
    cfg, _ = built
    with pytest.raises(guard.SealedSplitError):
        cards.build_cards(cfg, splits=["test"])


# ---------- AC5.7 forbidden wording ----------


def test_generated_cards_have_no_forbidden_wording(built):
    cfg, _ = built
    for path in Path(cfg["cards"]["dir"]).glob("*.md"):
        low = path.read_text(encoding="utf-8").lower()
        for phrase in cfg["cards"]["forbidden"]:
            assert phrase not in low, (path.name, phrase)


def test_repo_text_has_no_forbidden_wording():
    """README, app, smoke app and committed cards (AC5.7)."""
    hits = []
    for rel in CFG["cards"]["scan_paths"]:
        p = REPO / rel
        files = (
            [p]
            if p.is_file()
            else [f for f in p.rglob("*") if f.is_file() and f.suffix in (".py", ".md", ".txt")]
            if p.exists()
            else []
        )
        for f in files:
            low = f.read_text(encoding="utf-8", errors="ignore").lower()
            hits += [(str(f.relative_to(REPO)), ph) for ph in CFG["cards"]["forbidden"] if ph in low]
    assert not hits, hits


def test_check_wording_helper():
    assert cards.forbidden_phrases("This pattern is PROFITABLE.", CFG) == ["profitable"]
    assert cards.forbidden_phrases("In the val period the pattern returned 3.1 %.", CFG) == []


# ---------- review round 1 ----------


def _sections(text: str) -> dict[str, str]:
    """Split a pattern card into per-symbol blocks keyed by the symbol line."""
    out, cur = {}, None
    for line in text.splitlines():
        if line.endswith("USDT") and " " not in line:
            cur = line
            out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return {k: "\n".join(v) for k, v in out.items()}


def test_each_symbol_block_matches_its_own_rows(built):
    cfg, _ = built
    res = Path(cfg["results"]["dir"])
    bt = pd.read_parquet(res / "backtests.parquet")
    sel = json.loads((res / "selection.json").read_text())
    cost = cfg["cards"]["cost_bps"]
    for row in sel["selected"]:
        short = cards._PATTERNS[row["pattern"]]
        text = (Path(cfg["cards"]["dir"]) / f"TL-RESULTS-{short}-VAL.md").read_text()
        block = _sections(text)[row["symbol"]]
        r = bt.loc[
            bt["pattern"].eq(row["pattern"])
            & bt["symbol"].eq(row["symbol"])
            & bt["params_id"].eq(row["params_id"])
            & bt["split"].eq("val")
            & bt["cost_bps"].eq(cost)
        ].iloc[0]
        assert f"Params (selected on val): {row['params_id']}" in block
        assert f"Sharpe: {r['sharpe']:.2f}" in block
        assert f"Cumulative return: {r['cum_return'] * 100:.1f} %" in block
        assert f"Trades: {int(r['n_trades'])}" in block


def test_cards_reject_empty_selection(built):
    cfg, _ = built
    p = Path(cfg["results"]["dir"]) / "selection.json"
    sel = json.loads(p.read_text())
    sel["selected"] = []
    p.write_text(json.dumps(sel))
    with pytest.raises(ValueError, match="selection"):
        cards.build_cards(cfg)


def test_cards_reject_missing_split_rows(built):
    cfg, _ = built
    p = Path(cfg["results"]["dir"]) / "backtests.parquet"
    bt = pd.read_parquet(p)
    bt.loc[~bt["split"].eq("val")].to_parquet(p)
    with pytest.raises(ValueError, match="val"):
        cards.build_cards(cfg)


def test_regime_ci_level_and_cost_come_from_table(built):
    cfg, _ = built
    p = Path(cfg["regimes"]["dir"]) / "per_regime.parquet"
    t = pd.read_parquet(p)
    assert {"cost_bps", "ci_level"} <= set(t.columns)
    t["ci_level"] = 0.9
    t.to_parquet(p)
    cards.build_cards(cfg)
    text = (Path(cfg["cards"]["dir"]) / "TL-RESULTS-REGIMES-VAL.md").read_text()
    assert "90 % CI" in text and "95 % CI" not in text
    t["cost_bps"] = 5
    t.to_parquet(p)
    with pytest.raises(ValueError, match="cost"):
        cards.build_cards(cfg)


def test_too_few_events_prints_actual_n(built):
    cfg, _ = built
    p = Path(cfg["results"]["dir"]) / "events.parquet"
    ev = pd.read_parquet(p)
    ev["too_few"] = True
    ev["n"] = 5
    ev.to_parquet(p)
    cards.build_cards(cfg)
    text = (Path(cfg["cards"]["dir"]) / "TL-RESULTS-P1-VAL.md").read_text()
    m = re.findall(r"too few events \(n = (\d+) < (\d+)\)", text)
    assert m and all(int(b) == cfg["event_study"]["min_events"] for _, b in m)


def test_regimes_card_header_and_comparator(built):
    cfg, _ = built
    t = pd.read_parquet(Path(cfg["regimes"]["dir"]) / "per_regime.parquet")
    assert "bh_mean_return" in t.columns
    text = (Path(cfg["cards"]["dir"]) / "TL-RESULTS-REGIMES-VAL.md").read_text()
    base = re.search(r"^Baseline: (.*)$", text, flags=re.M).group(1)
    assert "random timing" not in base and "buy-and-hold" in base and "gross" in base
    val = t.loc[t["split"].eq("val")]
    first = val.loc[val["pattern"].eq(sorted(val["pattern"])[0])]
    attributed = first.groupby("symbol")["hours"].sum()
    hours_line = re.search(r"^Hours: (.*)$", text, flags=re.M).group(1)
    for sym, h in attributed.items():
        assert str(int(h)) in hours_line, (sym, h, hours_line)
    for row in val.itertuples(index=False):
        assert f"buy-and-hold {row.bh_mean_return * 10000:.1f} bps" in text


def test_event_stat_labelled_gross(built):
    cfg, _ = built
    text = (Path(cfg["cards"]["dir"]) / "TL-RESULTS-P1-VAL.md").read_text()
    for line in text.splitlines():
        if line.startswith("Event study"):
            assert "gross" in line


# ---------- review round 2 ----------


def test_cards_reject_event_threshold_mismatch(built):
    cfg, _ = built
    p = Path(cfg["results"]["dir"]) / "events.parquet"
    ev = pd.read_parquet(p)
    ev["n"], ev["too_few"] = 20, True
    ev.to_parquet(p)
    cfg["event_study"]["min_events"] = 10  # table built with a different threshold
    with pytest.raises(ValueError, match="min_events|threshold"):
        cards.build_cards(cfg)


def test_cards_reject_regime_tables_without_the_split(built):
    cfg, _ = built
    for name in ("per_regime.parquet", "regime_share.parquet"):
        p = Path(cfg["regimes"]["dir"]) / name
        t = pd.read_parquet(p)
        t.loc[t["split"].ne("val")].to_parquet(p)
    with pytest.raises(ValueError, match="val"):
        cards.build_cards(cfg, splits=["val"])
