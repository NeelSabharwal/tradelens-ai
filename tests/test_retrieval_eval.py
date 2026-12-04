"""T3.4 / AC3.6 — retrieval metrics (Hit@k, MRR) and the dev-set loader with its 3-question fixture."""

from __future__ import annotations

import pytest

from tradelens import rag_eval
from tradelens.config import load_config

CFG = load_config()


def test_hit_and_reciprocal_rank():
    assert rag_eval.hit_at_k(["QC07", "WP05", "QC01"], ["QC01"], 4) is True
    assert rag_eval.hit_at_k(["QC07", "WP05", "QC01"], ["QC01"], 2) is False
    assert rag_eval.reciprocal_rank(["QC07", "WP05", "QC01"], ["QC01", "WP05"]) == pytest.approx(0.5)
    assert rag_eval.reciprocal_rank(["QC07"], ["QC01"]) == 0.0


def test_doc_ranking_dedups_chunks_of_same_doc():
    hits = [("QC01-000", "QC01", 0.9), ("QC01-001", "QC01", 0.8), ("WP05-002", "WP05", 0.7)]
    assert rag_eval.ranked_docs(hits) == ["QC01", "WP05"]


def test_evaluate_retrieval_on_answerable_only():
    questions = [
        {"id": "Q1", "answerable": True, "question": "a", "gold_docs": ["QC01"]},
        {"id": "Q2", "answerable": True, "question": "b", "gold_docs": ["WP05"]},
        {"id": "Q3", "answerable": False, "question": "c", "gold_docs": []},
    ]
    fake = {
        "a": [("QC01-0", "QC01", 0.9)],
        "b": [("X-0", "QC09", 0.5), ("WP05-1", "WP05", 0.4)],
        "c": [("Y", "QC02", 0.2)],
    }
    out = rag_eval.evaluate_retrieval(questions, lambda q, k: fake[q][:k], k=4)
    assert out["n_answerable"] == 2
    assert out["hit_at_k"] == pytest.approx(1.0)
    assert out["mrr"] == pytest.approx((1 + 0.5) / 2)
    assert [r["id"] for r in out["per_question"]] == ["Q1", "Q2", "Q3"]
    assert out["per_question"][2]["top_score"] == pytest.approx(0.2)  # unanswerable kept for τ selection


def test_dev_loader_falls_back_to_fixture(tmp_path):
    import copy

    cfg = copy.deepcopy(CFG)
    cfg["eval"]["rag_dev"] = str(tmp_path / "missing.yaml")
    qs, source = rag_eval.load_dev_questions(cfg)
    assert source.endswith("rag_dev_fixture.yaml")
    assert [q["id"] for q in qs] == ["F01", "F02", "F03"]


def test_dev_loader_never_reads_test_set(monkeypatch):
    import copy

    cfg = copy.deepcopy(CFG)
    cfg["eval"]["rag_dev"] = cfg["eval"]["rag_test"]
    with pytest.raises(ValueError):
        rag_eval.load_dev_questions(cfg)
