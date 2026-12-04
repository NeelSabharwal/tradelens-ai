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


def test_dev_file_with_test_set_content_is_refused(tmp_path):
    """Review M3: a dev path that is a copy/alias of the sealed set is refused by content hash, not only by path."""
    import copy
    import hashlib

    cfg = copy.deepcopy(CFG)
    dev = tmp_path / "dev.yaml"
    dev.write_text("questions: []\n")
    lock = tmp_path / "lock.sha256"
    lock.write_text(hashlib.sha256(dev.read_bytes()).hexdigest() + "  eval/rag_test.yaml\n")
    cfg["eval"]["rag_dev"] = str(dev)
    cfg["eval"]["rag_test_sha256"] = str(lock)
    with pytest.raises(ValueError):
        rag_eval.load_dev_questions(cfg)


class _FakeEmbedder:
    def get_sentence_embedding_dimension(self):
        return 4

    def encode(self, texts, normalize_embeddings=True):
        import numpy as np

        out = np.array([[len(t), t.count("a"), t.count("e"), 1.0] for t in texts], dtype="float32")
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def test_index_is_bound_to_its_chunk_table(tmp_path):
    """Review M3: an index built from one chunk table cannot be loaded against another with the same row count."""
    import pandas as pd

    from tradelens import index as idx

    a = pd.DataFrame({"chunk_id": ["D-000", "D-001"], "doc_id": ["D", "D"], "text": ["alpha", "beta"]})
    b = a.assign(text=["gamma", "delta"])
    path = tmp_path / "faiss.index"
    idx.save(idx.build_index(a, _FakeEmbedder()), path, idx.chunks_digest(a))
    assert idx.load(path, idx.chunks_digest(a)).ntotal == 2
    with pytest.raises(ValueError, match="chunk"):
        idx.load(path, idx.chunks_digest(b))


def test_malformed_test_lock_is_refused(tmp_path):
    """Review M3 round 2: the dev guard fails closed on a malformed or truncated lock."""
    import copy

    cfg = copy.deepcopy(CFG)
    lock = tmp_path / "lock.sha256"
    lock.write_text("ABC123  eval/rag_test.yaml\n")
    cfg["eval"]["rag_test_sha256"] = str(lock)
    with pytest.raises(ValueError, match="sha256"):
        rag_eval.load_dev_questions(cfg)


def test_index_binding_covers_doc_ids_and_index_bytes(tmp_path):
    import pandas as pd

    from tradelens import index as idx

    a = pd.DataFrame({"chunk_id": ["D-000", "D-001"], "doc_id": ["D", "D"], "text": ["alpha", "beta"]})
    assert idx.chunks_digest(a) != idx.chunks_digest(a.assign(doc_id=["D", "E"]))
    path = tmp_path / "faiss.index"
    idx.save(idx.build_index(a, _FakeEmbedder()), path, idx.chunks_digest(a))
    other = tmp_path / "other.index"
    idx.save(idx.build_index(a.assign(text=["x", "yy"]), _FakeEmbedder()), other, idx.chunks_digest(a))
    path.write_bytes(other.read_bytes())  # stale/foreign binary next to the current sidecar
    with pytest.raises(ValueError):
        idx.load(path, idx.chunks_digest(a))
