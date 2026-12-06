"""Smarter answers, retrieval part (owner, 6 Dec 2026): dense top 20 re-ranked by a cross-encoder.

- New `retrieval.mode: dense_rerank`: the dense retriever returns its top `reranker.depth` chunks; the cross-encoder
  (`reranker.model`) re-orders them; the top k are returned with the cross-encoder score as `score`.
- So the existing τ gate (best score < τ → refusal) runs on the cross-encoder score with no change to `ask.py`. τ is
  re-picked on dev for this mode (`scripts/compare_retrievers.py`), and k stays 4 (target 1 is Hit@4).
- The other modes are unchanged (hybrid_rerank keeps dense cosines, EXT-R1).
Fakes only: no model downloads.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tradelens import hybrid
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()


def _dense(q, k):
    rows = [(f"D{i}-000", f"D{i}", 0.9 - i * 0.05) for i in range(10)]
    _dense.asked.append(k)
    return rows[:k]


_dense.asked = []


def test_modes():
    assert "dense_rerank" in hybrid.MODES
    assert hybrid.MODES[:3] == ("dense", "hybrid", "hybrid_rerank")  # existing order kept


def test_dense_rerank_orders_by_cross_encoder_and_reports_its_score():
    texts = {f"D{i}-000": f"text {i}" for i in range(10)}
    ce = {f"text {i}": float(i) for i in range(10)}  # reverses the dense order
    search = hybrid.DenseRerankRetriever(_dense, texts, lambda q, ts: [ce[t] for t in ts], depth=5).search
    _dense.asked.clear()
    hits = search("q", 2)
    assert _dense.asked == [5]  # depth candidates from dense
    assert hits == [("D4-000", "D4", 4.0), ("D3-000", "D3", 3.0)]
    assert search("q", 0) == []
    _dense.asked.clear()
    assert len(search("q", 8)) == 8 and _dense.asked == [8]  # callers may ask for more than depth


def test_make_retriever_accepts_the_mode():
    src = (REPO / "src/tradelens/llm.py").read_text(encoding="utf-8")
    assert "dense_rerank" in src and "DenseRerankRetriever(" in src


def test_config_uses_dense_rerank_with_a_dev_tau_and_k4():
    r = CFG["retrieval"]
    assert r["mode"] == "dense_rerank" and r["k"] == 4
    assert r["reranker"]["depth"] == 20
    report = json.loads((REPO / "eval/results/retriever_compare_dev.json").read_text(encoding="utf-8"))
    row = next(row for row in report["rows"] if row["mode"] == "dense_rerank")
    assert r["tau"] == pytest.approx(row["tau"], abs=5e-4)  # τ chosen on dev for this mode
    assert row["false_refusals"] <= 2 and row["correct_refusals"] >= 6 and row["hit_at_k"] >= 16 / 19


def test_space_ships_the_reranker_requirement():
    reqs = (REPO / "app/requirements.txt").read_text(encoding="utf-8")
    assert "sentence-transformers==" in reqs  # CrossEncoder lives there; the model downloads at start like the embedder
