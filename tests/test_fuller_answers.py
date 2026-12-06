"""Fuller answers (live check, 6 Dec 2026): the 7B answered "How should a backtest handle transaction costs?" with
one near-verbatim sentence from the top chunk. On dev, 17 of its 20 answers cited a single source. The RAG prompt
now asks the model to use and cite every relevant context block. It is measured on dev
(`eval/results/llm_compare_dev/r_ol7b_rerank_multi.json`, Ollama 4-bit) against the run before the change.
The number, citation and wording post-checks are unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

from tradelens import ask

REPO = Path(__file__).resolve().parents[1]
DEV = REPO / "eval/results/llm_compare_dev"
HIT = {"chunk_id": "QC08-000", "doc_id": "QC08", "title": "t", "source": "s", "text": "Execute on the next bar."}


def test_rag_prompt_asks_for_every_relevant_source():
    prompt = ask.build_prompt("How?", [dict(HIT, score=1.0)], {})
    assert ask.USE_ALL_SOURCES in prompt
    assert prompt.index(ask.USE_ALL_SOURCES) < prompt.index("Maximum 5 sentences.")


def test_tool_prompt_is_unchanged_by_it():
    prompt = ask.build_prompt("How?", [], {"TL-TOOL-P1-2023-01-01-2023-12-31": "[TL-TOOL-P1-2023-01-01-2023-12-31] x"})
    assert ask.USE_ALL_SOURCES not in prompt


def test_dev_run_with_the_new_prompt_keeps_the_pass_rate_and_cites_more_sources():
    before = json.loads((DEV / "r_ol7b_rerank.json").read_text(encoding="utf-8"))["summary"]
    after = json.loads((DEV / "r_ol7b_rerank_multi.json").read_text(encoding="utf-8"))
    summary = after["summary"]
    assert summary["n_questions"] == 26
    rate_before = before["n_llm_accepted"] / before["n_generated"]
    assert summary["n_llm_accepted"] / summary["n_generated"] >= rate_before - 0.05  # at most one more rejection in 20
    multi = sum(len(set(row.get("cited") or [])) >= 2 for row in after["rows"] if row["mode"] == "llm")
    assert multi >= 6  # before: 3 of 20 accepted answers cited two or more sources
