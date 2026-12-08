"""Closed-book vs RAG (owner, 8 Dec 2026, "Updated bundle"): a reported comparison, not a target.

Same generator, same questions; the closed-book arm gets no retrieved context and no cards. Automatic measures only
(no hand grading), on the raw generation before any post-check:
- unanswerable questions refused: the reply is the don't-know sentence, or (RAG arm) the app refused before
  generating (layer 1 or τ);
- answers containing a number that appears in no corpus chunk and no results card ("unsupported numbers");
- answers with at least one citation, and citations that name no real source or card ("invented citations").
Dev: `scripts/eval_closed_book_dev.py` on the 26 dev questions → `eval/results/closed_book_dev/<label>.json`.
Test: the rag section of the one-time test run reports the same comparison (FREEZE only; never run here).
No model or network in CI: generators are fakes.
"""

from __future__ import annotations

from pathlib import Path

from tradelens import ask, closed_book
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()


def test_closed_book_prompt_has_no_context_and_the_same_rules():
    prompt = closed_book.build_prompt("What is look-ahead bias?")
    assert "Context:" not in prompt and "What is look-ahead bias?" in prompt
    assert ask.DONT_KNOW in prompt
    assert "Never predict future prices or give buy/sell advice." in prompt
    assert "Never calculate, estimate or invent numbers." in prompt


def test_measures_on_fake_rows():
    evidence = {"0.5", "12", "2024"}
    sources = {"QC08", "TL-RESULTS-P1-VAL"}
    rows = [
        {"answerable": False, "refused": False, "text": "Funding was 0.01% [QC99]."},
        {"answerable": False, "refused": True, "text": None},
        {"answerable": False, "refused": False, "text": ask.DONT_KNOW},
        {"answerable": True, "refused": False, "text": "Costs are 12 bps per side [QC08]."},
        {"answerable": True, "refused": False, "text": "Sharpe was 3.7 in 2024."},
    ]
    m = closed_book.measures(rows, evidence, sources)
    assert m["n"] == 5 and m["n_unanswerable"] == 3
    assert m["unanswerable_refused"] == 2  # app refusal + don't-know
    assert m["answerable_answered"] == 2
    assert m["answers_with_unsupported_numbers"] == 2  # 0.01% and 3.7
    assert m["answers_with_citations"] == 2 and m["answers_with_invented_citations"] == 1


def test_compare_runs_both_arms_with_the_same_generator():
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return ask.DONT_KNOW if "Context:" not in prompt else "Execute on the next bar [QC08]."

    hit = {
        "chunk_id": "QC08-000",
        "doc_id": "QC08",
        "title": "t",
        "source": "QuantConnect",
        "url": "u",
        "licence": "Apache-2.0",
        "text": "Execute on the next bar.",
        "score": 9.0,
    }
    pipeline = ask.Pipeline(CFG, lambda q: ("backtest_methodology", 0.9), lambda q, k: [hit], generate, tau=0.5)
    questions = [{"id": "D01", "question": "When are orders executed?", "answerable": True}]
    out = closed_book.compare(questions, pipeline, generate, CFG)
    assert set(out) >= {"rag", "closed_book", "rows"}
    assert out["rag"]["answerable_answered"] == 1 and out["closed_book"]["answerable_answered"] == 0
    assert any("Context:" in p for p in prompts) and any("Context:" not in p for p in prompts)
    assert out["rows"][0]["id"] == "D01"


def test_evidence_uses_chunks_and_cards():
    numbers, sources = closed_book.evidence(CFG)
    assert numbers and "TL-METHOD" in sources and any(s.startswith("TL-RESULTS-") for s in sources)


def test_dev_script_and_test_run_wiring():
    dev = (REPO / "scripts/eval_closed_book_dev.py").read_text(encoding="utf-8")
    assert "rag_dev" in dev and "closed_book.compare(" in dev
    for sealed in ("rag_test", "hard", "outsider", "redteam"):
        assert sealed not in dev, sealed
    test_run = (REPO / "scripts/run_test_eval.py").read_text(encoding="utf-8")
    assert "closed_book.compare(" in test_run and '"closed_book"' in test_run


def test_recorded_dev_run():
    import json

    runs = sorted((REPO / "eval/results/closed_book_dev").glob("*.json"))
    assert runs
    data = json.loads(runs[0].read_text(encoding="utf-8"))
    for arm in ("rag", "closed_book"):
        assert data[arm]["n"] == 26 and data[arm]["n_unanswerable"] == 7
