"""D1 "How it decided" panel and D3 corpus map (extension plan, after-freeze items, built early on a branch).

- D1 shows, for each answer:
  - the intent probabilities (all classes when the classifier exposes them);
  - every retrieved chunk's score against τ;
  - which guard fired.
  It reads the AskResult the pipeline already returns; answers are unchanged.
- D3 is a precomputed 2-D UMAP of the authorised chunk embeddings, coloured by source.
  - The query is placed at the score-weighted mean of its retrieved neighbours (no UMAP at request time).
  - Sealed results-card chunks are never in the map.
Fakes only: no model downloads, no sealed data.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tradelens import ask, corpus_map, explain
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
CLASSES = CFG["intents"]["classes"]


def _hit(chunk_id, score):
    doc_id = chunk_id.rsplit("-", 1)[0]
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "title": f"title {doc_id}",
        "source": "QuantConnect",
        "url": "https://example.org",
        "licence": "Apache-2.0",
        "text": "Use decision-time data. Execute on the next bar.",
        "score": score,
    }


def _result(intent="mean_reversion", conf=0.9, hits=None, tau=0.5):
    hits = [_hit("QC08-000", 0.71), _hit("QC05-002", 0.44)] if hits is None else hits
    pipeline = ask.Pipeline(copy.deepcopy(CFG), lambda q: (intent, conf), lambda q, k: hits, generate=None, tau=tau)
    return pipeline.answer("How do I test mean reversion?")


# ---------- AskResult carries chunk ids (answers unchanged) ----------


def test_sources_carry_chunk_ids_without_changing_the_answer():
    hits = [_hit("QC08-000", 0.71)]
    result = _result(hits=hits)
    assert [s["chunk_id"] for s in result.sources] == ["QC08-000"]
    assert [s["id"] for s in result.sources] == ["QC08"]
    assert "QC08-000" not in result.answer


# ---------- D1 ----------


def test_decision_summary_answered():
    result = _result()
    probs = {c: 0.02 for c in CLASSES} | {"mean_reversion": 0.9}
    d = explain.decision(result, probabilities=probs)
    assert d["intent"] == "mean_reversion" and d["confidence"] == pytest.approx(0.9)
    assert [p[0] for p in d["probabilities"]][0] == "mean_reversion"  # sorted, highest first
    assert len(d["probabilities"]) == len(CLASSES)
    assert d["tau"] == pytest.approx(0.5)
    assert [(r["chunk_id"], r["passes_tau"]) for r in d["retrieval"]] == [("QC08-000", True), ("QC05-002", False)]
    assert d["guard"] == "none"


@pytest.mark.parametrize(
    ("kwargs", "guard"),
    [
        ({"intent": "out_of_scope", "conf": 0.95}, "out_of_scope"),
        # a pattern intent with an attached results card skips τ (owner Q4), so use a non-pattern intent here
        ({"intent": "backtest_methodology", "hits": [_hit("QC08-000", 0.30)]}, "no_match"),
    ],
)
def test_decision_summary_names_the_guard(kwargs, guard):
    d = explain.decision(_result(**kwargs))
    assert d["guard"] == guard
    assert d["guard_text"] == explain.GUARDS[guard]
    assert d["probabilities"] is None  # not supplied: only the predicted intent and confidence are shown


def test_every_refusal_reason_has_guard_text():
    for reason in ("out_of_scope", "no_match", "empty_question", "retrieval_unavailable", "dont_know", "none"):
        assert explain.GUARDS[reason]


def test_decision_markdown_shows_scores_tau_and_guard():
    md = explain.decision_markdown(_result(intent="backtest_methodology", hits=[_hit("QC08-000", 0.30)]))
    assert "0.30" in md and "0.50" in md  # the score and τ
    assert explain.GUARDS["no_match"] in md
    for word in ("profitable", "predicts", "buy", "sell"):
        assert word not in md.lower()


def test_classifier_exposes_probabilities():
    from tradelens import intent_models

    assert callable(getattr(intent_models.IntentClassifier, "probabilities", None))


# ---------- D3 ----------


def _chunks():
    ids = [f"QC0{i}-000" for i in range(6)] + [f"AX0{i}-000" for i in range(6)]
    ids += ["TL-RESULTS-P1-VAL-000", "TL-RESULTS-P1-TEST-000"]
    df = pd.DataFrame({"chunk_id": ids, "doc_id": [c.rsplit("-", 1)[0] for c in ids]})
    df["title"] = df["doc_id"]
    df["source"] = np.where(df["doc_id"].str.startswith("QC"), "QuantConnect", "arXiv")
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(len(df), 8)).astype("float32")
    emb[:6] += 4  # two clear groups
    return df, emb


def _small_cfg():
    cfg = copy.deepcopy(CFG)
    cfg["corpus_map"]["n_neighbors"] = 4
    return cfg


def test_config_block():
    c = CFG["corpus_map"]
    assert c["seed"] == 42 and c["path"] == "artifacts/corpus_map.parquet"
    assert c["n_neighbors"] >= 2 and 0 <= c["min_dist"] < 1


def test_build_map_excludes_sealed_chunks_and_is_deterministic():
    df, emb = _chunks()
    a = corpus_map.build_map(df, emb, _small_cfg())
    b = corpus_map.build_map(df, emb, _small_cfg())
    assert list(a.columns) == ["chunk_id", "doc_id", "title", "source", "x", "y"]
    assert "TL-RESULTS-P1-TEST-000" not in set(a["chunk_id"])  # sealed card never mapped
    assert "TL-RESULTS-P1-VAL-000" in set(a["chunk_id"])
    pd.testing.assert_frame_equal(a, b)
    assert np.isfinite(a[["x", "y"]].to_numpy()).all()


def test_place_query_is_the_score_weighted_mean_of_mapped_hits():
    m = pd.DataFrame({"chunk_id": ["A-000", "B-000", "C-000"], "x": [0.0, 2.0, 9.0], "y": [0.0, 4.0, 9.0]})
    hits = [
        {"chunk_id": "A-000", "score": 0.6},
        {"chunk_id": "B-000", "score": 0.2},
        {"chunk_id": "Z-000", "score": 0.9},
    ]
    x, y = corpus_map.place_query(m, hits)
    assert x == pytest.approx((0.0 * 0.6 + 2.0 * 0.2) / 0.8) and y == pytest.approx((0.0 * 0.6 + 4.0 * 0.2) / 0.8)
    assert corpus_map.place_query(m, [{"chunk_id": "Z-000", "score": 0.9}]) is None
    assert corpus_map.place_query(m, []) is None


def test_map_figure_highlights_neighbours():
    import matplotlib

    matplotlib.use("Agg")
    df, emb = _chunks()
    m = corpus_map.build_map(df, emb, _small_cfg())
    fig = corpus_map.map_figure(m, [{"chunk_id": "QC01-000", "score": 0.7}])
    assert fig.axes and fig.axes[0].get_legend() is not None
    corpus_map.map_figure(m, [])  # no hits: the map alone


def test_build_script_and_space_bundle():
    src = (REPO / "scripts/build_corpus_map.py").read_text(encoding="utf-8")
    assert "build_map(" in src and "chunks_path" in src and "rag_test" not in src
    space = (REPO / "scripts/build_space.py").read_text(encoding="utf-8")
    assert "corpus_map" in space


# ---------- app wiring ----------


def test_app_has_the_panels_and_keeps_ask_handler(monkeypatch):
    monkeypatch.setenv("TRADELENS_LLM_BACKEND", "extractive")
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    from tradelens import app_ui

    src = (REPO / "src/tradelens/app_ui.py").read_text(encoding="utf-8")
    assert '"How it decided"' in src and '"Corpus map"' in src
    pipeline = ask.Pipeline(CFG, lambda q: ("mean_reversion", 0.9), lambda q, k: [_hit("QC08-000", 0.7)], None, tau=0.5)
    outputs = app_ui.ask_handler("How do I test mean reversion?", pipeline)
    assert len(outputs) == 5  # unchanged: answer, badge, intent, sources, cards
    explained = app_ui.explain_outputs(pipeline.answer("How do I test mean reversion?"), None, None)
    assert explain.GUARDS["none"] in explained[0]


def test_markdown_explains_a_low_confidence_fallback():
    """The intent can differ from the top class: below the confidence threshold the classifier routes to a fallback."""
    result = _result(intent="backtest_methodology", conf=0.44)
    probs = {c: 0.01 for c in CLASSES} | {"mean_reversion": 0.44, "momentum_trend": 0.33, "backtest_methodology": 0.16}
    md = explain.decision_markdown(result, probabilities=probs)
    assert explain.FALLBACK_NOTE in md
    agreed = explain.decision_markdown(_result(), probabilities={c: 0.02 for c in CLASSES} | {"mean_reversion": 0.9})
    assert explain.FALLBACK_NOTE not in agreed
