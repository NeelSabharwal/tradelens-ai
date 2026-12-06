"""Smarter answers, generator part (owner, 6 Dec 2026: "go ahead with the 7B generator").

- On the 26 dev questions with the deployed retrieval (dense_rerank), the 7B (Ollama 4-bit, laptop CPU) had every
  generated answer pass the post-check; the 3B had 16 of 21. So the Space's `gpu` backend uses Qwen2.5-7B-Instruct.
- The local CPU model and the ZeroGPU duration (owner, 5 Dec 2026: 15 s) are unchanged.
- The 7B dev run answered one unanswerable question with "I don't have that information … [WP03]": a don't-know
  sentence with a citation must count as "don't know" on every route, not as an answer.
Fakes only: no model downloads.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tradelens import ask
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
DEV = REPO / "eval/results/llm_compare_dev"


def test_config_selects_the_7b_on_gpu_only():
    llm = CFG["llm"]
    assert llm["gpu_model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert llm["cpu_model"] == "Qwen/Qwen2.5-0.5B-Instruct" and llm["gpu_duration_s"] == 15


def test_dev_comparison_supports_the_choice():
    small = json.loads((DEV / "r_ol3b_rerank.json").read_text(encoding="utf-8"))["summary"]
    large = json.loads((DEV / "r_ol7b_rerank.json").read_text(encoding="utf-8"))["summary"]
    assert small["n_questions"] == large["n_questions"] == 26
    assert large["n_llm_accepted"] > small["n_llm_accepted"] and not large["rejections"]


def _hit():
    return {
        "chunk_id": "QC08-000",
        "doc_id": "QC08",
        "title": "t",
        "source": "QuantConnect",
        "url": "u",
        "licence": "Apache-2.0",
        "text": "Execute on the next bar. Include costs.",
        "score": 0.9,
    }


@pytest.mark.parametrize("raw", [f"{ask.DONT_KNOW} [QC08]", f"{ask.DONT_KNOW} [QC08].", f"[QC08] {ask.DONT_KNOW}"])
def test_dont_know_with_a_citation_is_a_refusal(raw):
    p = ask.Pipeline(CFG, lambda q: ("backtest_methodology", 0.9), lambda q, k: [_hit()], lambda prompt: raw, tau=0.5)
    result = p.answer("How should a backtest handle costs?")
    assert result.mode == "refused" and result.reason == "dont_know" and result.answer == ask.DONT_KNOW


def test_docs_name_the_7b():
    for rel in ("coord/SPEC.md", "README.md", "app/README.md"):
        assert "Qwen2.5-7B-Instruct" in (REPO / rel).read_text(encoding="utf-8"), rel
