"""M8 (T8.5, T8.6) — dev ablations, report tables, met/missed table, reproduce notebook. Fixtures only."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()


# ---------- T8.5 ablations: k and tau on the dev questions (AC8.5) ----------

DEV = [
    {"id": "D01", "answerable": True, "question": "q1", "gold_docs": ["QC01"]},
    {"id": "D02", "answerable": True, "question": "q2", "gold_docs": ["QC05"]},
    {"id": "DU01", "answerable": False, "question": "u1", "gold_docs": []},
]
RANKED = {
    "q1": [("QC02", 0.80), ("QC01", 0.70), ("QC03", 0.60), ("QC04", 0.55), ("QC05", 0.50), ("QC06", 0.45)],
    "q2": [("QC09", 0.40), ("QC08", 0.38), ("QC07", 0.37), ("QC06", 0.36), ("QC05", 0.35), ("QC04", 0.30)],
    "u1": [("QC03", 0.30), ("QC02", 0.20)],
}


def _retrieve(question, k):
    return [{"doc_id": d, "chunk_id": f"{d}-0", "score": s} for d, s in RANKED[question][:k]]


def _classify(question):
    return ("backtest_methodology", 0.9)


def test_ablation_grid_over_k_and_tau():
    from tradelens import ablation

    rows = ablation.retrieval_refusal_grid(DEV, _classify, _retrieve, CFG, ks=[2, 4, 6], taus={"on": 0.5, "off": None})
    by = {(r["k"], r["tau"]): r for r in rows}
    assert set(by) == {(k, t) for k in (2, 4, 6) for t in ("on", "off")}
    # Hit@k: q1 gold at rank 2 -> hit for all k; q2 gold at rank 5 -> hit only at k=6
    assert by[(2, "on")]["hits"] == 1 and by[(6, "on")]["hits"] == 2 and by[(4, "off")]["n_answerable"] == 2
    # tau on: q2 best 0.40 < 0.5 -> false refusal; u1 best 0.30 -> correct refusal
    assert by[(4, "on")]["false_refusals"] == 1 and by[(4, "on")]["correct_refusals"] == 1
    # tau off: no layer-2 refusals at all (keyword-style threshold is not applied either)
    assert by[(4, "off")]["false_refusals"] == 0 and by[(4, "off")]["correct_refusals"] == 0
    assert by[(4, "on")]["mrr"] == pytest.approx((1 / 2 + 0) / 2)


def test_generation_ablation_rows_from_saved_comparisons(tmp_path):
    from tradelens import ablation

    for label, acc in (("hf-0.5B", 3), ("hf-1.5B", 9), ("hf-3B", 16)):
        doc = {"summary": {"label": label, "n_generated": 20, "n_llm_accepted": acc, "rejections": {"x": 20 - acc}}}
        (tmp_path / f"{label}.json").write_text(json.dumps(doc), encoding="utf-8")
    rows = ablation.generation_rows(tmp_path)
    assert [r["model"] for r in rows] == ["hf-0.5B", "hf-1.5B", "hf-3B"]
    assert rows[2]["accepted"] == 16 and rows[2]["n_generated"] == 20


# ---------- T8.6 met/missed against the SPEC §1 targets (AC8.8) ----------


def test_targets_quote_spec_section_1():
    from tradelens import targets

    spec = (REPO / "coord/SPEC.md").read_text(encoding="utf-8")
    section1 = spec.split("## 1. Goal", 1)[1].split("## 2.", 1)[0]
    assert len(targets.TARGETS) >= 8
    for t in targets.TARGETS:
        assert t["spec_text"] in section1, t["id"]


def test_met_missed_is_pending_without_test_results(tmp_path):
    from tradelens import targets

    rows = targets.met_missed(tmp_path)
    assert rows and all(r["status"] == "pending (freeze)" for r in rows)


def test_met_missed_from_test_payloads(tmp_path):
    from tradelens import targets

    rag = {
        "provenance": {"name": "rag", "timestamp": "20261212T100000Z"},
        "payload": {
            "summary": {
                "hits_at_4": 17,
                "n_answerable": 19,
                "correct_refusals": 5,
                "n_unanswerable": 7,
                "false_refusals": 1,
                "answers_with_citations": 10,
                "answers_with_valid_citations": 10,
            }
        },
    }
    (tmp_path / "rag_20261212T100000Z.json").write_text(json.dumps(rag), encoding="utf-8")
    status = {r["id"]: r["status"] for r in targets.met_missed(tmp_path)}
    assert status["rag_hit4"] == "met"
    assert status["rag_refusals"] == "missed"
    assert status["rag_false_refusals"] == "met"
    assert status["rag_citations"] == "met"
    assert status["rag_graded_correct"] == "pending (grading)"  # needs the owner's grades
    assert status["clf_beats_baselines"] == "pending (freeze)"


# ---------- T8.6 report tables and reproduce notebook (AC8.6, AC8.7) ----------


def test_build_report_tables_writes_csv_and_markdown(tmp_path):
    import sys

    sys.path.insert(0, str(REPO / "scripts"))
    import build_report_tables

    written = build_report_tables.build(CFG, tmp_path)
    names = {p.name for p in written}
    for stem in (
        "backtests",
        "baselines",
        "random_timing",
        "per_regime",
        "regime_share",
        "classifier_val",
        "retrieval_dev",
        "met_missed",
    ):
        assert f"{stem}.csv" in names and f"{stem}.md" in names, stem
    text = "\n".join(p.read_text(encoding="utf-8") for p in written if p.suffix == ".md")
    assert not re.search(r"\bprofitable\b|will make money|\bpredicts\b|buy now|sell now", text, flags=re.I)
    import pandas as pd

    assert "test" not in set(pd.read_csv(tmp_path / "backtests.csv")["split"])  # sealed until the freeze


def test_reproduce_notebook():
    nb = json.loads((REPO / "notebooks/reproduce.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    for needle in ("git clone", "make setup", "make all", "build_report_tables.py"):
        assert needle in src, needle
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|HF_TOKEN\s*=|@[a-z0-9.-]+\.(com|fr)", src)


# ---------- M8 adversarial review fixes ----------

_FULL = {
    "hits_at_4": 19,
    "n_answerable": 19,
    "correct_refusals": 7,
    "n_unanswerable": 7,
    "false_refusals": 0,
    "answers_with_citations": 5,
    "answers_with_valid_citations": 5,
}


def _write_run(tmp_path, name, payload, *, logged=True):
    ts = "20261212T100000Z"
    (tmp_path / f"{name}_{ts}.json").write_text(
        json.dumps({"provenance": {"name": name, "timestamp": ts}, "payload": payload}), encoding="utf-8"
    )
    log = tmp_path / "test_runs.jsonl"
    if logged:
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"name": name, "timestamp": ts}) + "\n")
    return log


def test_met_missed_ignores_result_files_missing_from_the_ledger(tmp_path):
    from tradelens import targets

    log = _write_run(tmp_path, "rag", {"summary": _FULL}, logged=False)
    status = {r["id"]: r["status"] for r in targets.met_missed(tmp_path, run_log=log)}
    assert status["rag_hit4"] == "pending (freeze)"


def test_zero_cited_answers_do_not_meet_the_citation_target(tmp_path):
    from tradelens import targets

    summary = dict(_FULL, answers_with_citations=0, answers_with_valid_citations=0)
    log = _write_run(tmp_path, "rag", {"summary": summary})
    status = {r["id"]: r["status"] for r in targets.met_missed(tmp_path, run_log=log)}
    assert status["rag_hit4"] == "met" and status["rag_citations"] == "missed"


def test_skipped_prompt_baselines_leave_the_classifier_target_incomplete(tmp_path):
    from tradelens import targets

    table = [
        {"model": "B0", "t2_macro_f1": 0.1, "t3_oos_recall": 0.0},
        {"model": "FT 42", "t2_macro_f1": 0.9, "t3_oos_recall": 0.95},
    ]
    payload = {"table": table, "checkpoints": {"FT 42": "m"}, "prompts_skipped": True}
    log = _write_run(tmp_path, "classifier", payload)
    status = {r["id"]: r["status"] for r in targets.met_missed(tmp_path, run_log=log)}
    assert status["clf_beats_baselines"] == "incomplete (B4 skipped)"


def test_report_tables_include_event_studies(tmp_path):
    import sys

    sys.path.insert(0, str(REPO / "scripts"))
    import build_report_tables

    names = {p.name for p in build_report_tables.build(CFG, tmp_path)}
    assert {"events.csv", "events.md"} <= names


def test_report_builder_passes_the_ledger():
    text = (REPO / "scripts/build_report_tables.py").read_text(encoding="utf-8")
    assert "run_log=" in text
