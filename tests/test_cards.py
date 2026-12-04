"""T5.5 / AC5.6, AC5.7 — TL-RESULTS cards written only from computed tables; forbidden wording."""

from __future__ import annotations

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
