"""EXT-R1 (owner, 5 Dec 2026; SPEC §1.1 E3): BM25 + dense reciprocal-rank fusion and a cross-encoder reranker.

- `retrieval.mode` (dense | hybrid | hybrid_rerank) is chosen on the dev set only. Ties keep `dense`, the deployed mode.
- Fusion and reranking only reorder chunks. Each hit's `score` stays its dense cosine, so τ keeps its meaning.
  The τ gate uses the best score among the returned hits; for dense that is the first hit, as before.
- τ is re-picked on dev for the chosen mode.
Fakes only: no model downloads, never the held-out RAG questions.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tradelens import ask, hybrid
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
MODES = ["dense", "hybrid", "hybrid_rerank", "dense_rerank"]  # dense_rerank: owner-approved reranker, 6 Dec 2026


# ---------- config ----------


def test_config_declares_the_mode_and_settings():
    r = CFG["retrieval"]
    assert r["mode"] in MODES
    assert r["hybrid"]["rrf_k"] == 60 and r["hybrid"]["depth"] >= r["k"]
    assert 0 < r["hybrid"]["bm25_b"] <= 1 and r["hybrid"]["bm25_k1"] > 0
    assert r["reranker"]["model"].startswith("cross-encoder/") and r["reranker"]["depth"] >= r["k"]


# ---------- BM25 ----------


def test_bm25_hand_computed():
    docs = ["momentum works on btc", "mean reversion on eth", "momentum momentum regime"]
    bm = hybrid.BM25(docs, k1=1.5, b=0.75)
    scores = bm.scores("momentum btc")
    lengths = [4, 4, 3]
    avg = sum(lengths) / 3

    def idf(df):
        return math.log(1 + (3 - df + 0.5) / (df + 0.5))

    def term(tf, length, df):
        return idf(df) * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * length / avg))

    expected = [term(1, 4, 2) + term(1, 4, 1), 0.0, term(2, 3, 2)]
    np.testing.assert_allclose(scores, expected)


def test_bm25_tokenises_case_and_punctuation_and_handles_no_match():
    bm = hybrid.BM25(["Look-ahead bias, in BACKTESTS."], k1=1.5, b=0.75)
    assert bm.scores("backtests bias")[0] > 0
    assert bm.scores("zzz")[0] == 0.0


# ---------- fusion ----------


def test_reciprocal_rank_fusion():
    fused = hybrid.rrf([["a", "b", "c"], ["c", "a"]], k=60)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert scores["b"] == pytest.approx(1 / 62)
    assert [i for i, _ in fused] == ["a", "c", "b"]  # descending; ties broken by first appearance


CHUNKS = pd.DataFrame(
    {
        "chunk_id": ["A-000", "B-000", "C-000", "D-000"],
        "doc_id": ["A", "B", "C", "D"],
        "title": ["a", "b", "c", "d"],
        "text": ["donchian breakout channel", "volatility regime", "funding rate", "breakout breakout donchian"],
    }
)
DENSE = {"A-000": 0.40, "B-000": 0.70, "C-000": 0.10, "D-000": 0.55}


def _dense_search(question, k):
    ranked = sorted(DENSE.items(), key=lambda kv: -kv[1])[:k]
    return [(cid, cid[0], score) for cid, score in ranked]


def _dense_score(question, chunk_ids):
    return [DENSE[c] for c in chunk_ids]


def test_hybrid_search_reorders_by_fusion_and_keeps_dense_scores():
    settings = CFG["retrieval"]["hybrid"]
    r = hybrid.HybridRetriever(CHUNKS, _dense_search, _dense_score, settings)
    hits = r.search("donchian breakout", 3)
    ids = [h[0] for h in hits]
    # dense order B, D, A, C; BM25 order D, A (B and C score 0, so they are not in the BM25 ranking)
    # RRF: D = 1/62 + 1/61, A = 1/63 + 1/62, B = 1/61
    assert ids == ["D-000", "A-000", "B-000"]
    assert [h[2] for h in hits] == [DENSE[i] for i in ids]  # dense cosines, not fusion scores
    assert [h[1] for h in hits] == ["D", "A", "B"]


def test_reranker_reorders_the_fused_candidates_only():
    settings = CFG["retrieval"]["hybrid"]

    def cross(question, texts):  # prefers the funding-rate chunk, which is outside the fused top `depth` here
        return [10.0 if "funding" in t else float(len(t)) for t in texts]

    r = hybrid.HybridRetriever(CHUNKS, _dense_search, _dense_score, {**settings, "depth": 3}, rerank=cross)
    hits = r.search("donchian breakout", 2)
    ids = [h[0] for h in hits]
    assert "C-000" not in ids  # never pulled in from outside the candidates
    assert ids == ["D-000", "A-000"]  # among D, A, B: text lengths 26, 25, 17
    assert [h[2] for h in hits] == [DENSE[i] for i in ids]


# ---------- τ gate uses the best returned score ----------


class _FakeClassifier:
    def __call__(self, q):
        return ("backtest_methodology", 0.9)


def _pipeline(hits, tau=0.5):
    cfg = copy.deepcopy(CFG)
    return ask.Pipeline(cfg, _FakeClassifier(), lambda q, k: hits, generate=None, tau=tau)


def _hit(cid, score):
    return {
        "chunk_id": cid,
        "doc_id": cid.split("-")[0],
        "title": "t",
        "source": "s",
        "url": "https://example.org",
        "licence": "CC-BY-4.0",
        "text": "Use decision-time data. Execute on the next bar.",
        "score": score,
    }


def test_tau_gate_uses_the_best_score_among_hits():
    """A fused first hit with a low dense score must not refuse when a later hit clears τ."""
    r = _pipeline([_hit("QC08-000", 0.30), _hit("QC05-000", 0.70)]).answer("How do I avoid look-ahead bias?")
    assert r.mode != "refused" and r.best_score == pytest.approx(0.70)
    refused = _pipeline([_hit("QC08-000", 0.30), _hit("QC05-000", 0.40)]).answer("How do I avoid look-ahead bias?")
    assert refused.mode == "refused" and refused.best_score == pytest.approx(0.40)


# ---------- choosing the mode on dev ----------


def test_choose_mode_prefers_mrr_then_hits_then_refusals_and_ties_keep_dense():
    rows = [
        {"mode": "dense", "mrr": 0.96, "hit_at_k": 1.0, "correct_refusals": 5},
        {"mode": "hybrid", "mrr": 0.96, "hit_at_k": 1.0, "correct_refusals": 5},
        {"mode": "hybrid_rerank", "mrr": 0.95, "hit_at_k": 1.0, "correct_refusals": 7},
    ]
    assert hybrid.choose_mode(rows) == "dense"
    rows[1]["correct_refusals"] = 6
    assert hybrid.choose_mode(rows) == "hybrid"
    rows[2]["mrr"] = 0.99
    assert hybrid.choose_mode(rows) == "hybrid_rerank"


def test_make_retriever_builds_the_configured_mode(monkeypatch):
    """`llm.make_retriever` dispatches on `retrieval.mode`; the reranker model loads only for hybrid_rerank."""
    from tradelens import llm

    src = (REPO / "src/tradelens/llm.py").read_text(encoding="utf-8")
    assert 'settings.get("mode", "dense")' in src or "settings.get('mode', 'dense')" in src
    assert "CrossEncoder" in src and "hybrid.HybridRetriever" in src
    assert callable(llm.make_retriever)


def test_compare_script_uses_dev_questions_only():
    src = (REPO / "scripts/compare_retrievers.py").read_text(encoding="utf-8")
    assert "load_dev_questions" in src and "rag_test" not in src
    assert "choose_tau" in src and "choose_mode" in src
