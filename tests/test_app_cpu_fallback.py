"""Owner Q9 option A (5 Dec 2026): when the GPU call fails (quota or error), the fallback runs the same classifier and
dense retrieval on CPU with the same τ, so refusals match the GPU path. Only generation needs the GPU.
The CPU models load lazily, on the first fallback, so the ZeroGPU main process starts as before.
If the CPU models cannot be built or retrieval fails on CPU too, the keyword fallback (Q5) still answers.
Fakes only (subprocess, like tests/test_app.py), except the `slow` dev-set check.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
TAU = CFG["retrieval"]["tau"]

# GPU-side models raise a ZeroGPU-style quota error; CPU-side models work and log every build.
_PRELUDE = """
import sys; sys.path.insert(0, 'app')
from tradelens import ask, llm
Quota = type('ZeroGPUQuotaExceeded', (Exception,), {})
BUILT = []
SCORE = float(sys.argv[1])
def hit(score):
    return {"chunk_id": "QC08-000", "doc_id": "QC08", "title": "Mean Reversion", "source": "QuantConnect",
            "url": "https://example.org/qc08", "licence": "Apache-2.0",
            "text": "Use decision-time data. Execute on the next bar.", "score": score}
def make_classifier(cfg, device="cpu"):
    BUILT.append(("classifier", device))
    if device == "cuda":
        def classify(q): raise Quota("quota")
        return classify, "fake-ft"
    return (lambda q: ("backtest_methodology", 0.9)), "fake-ft"
def make_retriever(cfg, device="cpu"):
    BUILT.append(("retriever", device))
    return lambda q, k: [hit(SCORE)]
llm.make_classifier = make_classifier
llm.make_retriever = make_retriever
llm.make_generate = lambda *a, **k: None
import app
"""


def _run(body: str, score: float) -> subprocess.CompletedProcess:
    env = dict(os.environ, TRADELENS_LLM_BACKEND="gpu", GRADIO_ANALYTICS_ENABLED="False")
    return subprocess.run(
        [sys.executable, "-c", _PRELUDE + body, str(score)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _last(out: subprocess.CompletedProcess) -> str:
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip().splitlines()[-1]


def test_quota_fallback_applies_tau_and_refuses_a_weak_match():
    out = _run(
        "r = app.PIPELINE.answer('What funding rate did BTCUSDT perpetual futures pay?')\nprint(r.mode)", TAU - 0.1
    )
    assert _last(out) == "refused"


def test_quota_fallback_answers_a_strong_match_with_the_quota_header():
    body = (
        "r = app.PIPELINE.answer('How can I test mean reversion without look-ahead bias?')\n"
        "print(r.mode, r.reason, r.answer.startswith(ask.QUOTA_HEADER), r.tau)"
    )
    out = _run(body, TAU + 0.1)
    assert _last(out) == f"extractive gpu_quota True {TAU}"


def test_cpu_models_load_lazily_and_once():
    body = (
        "before = list(BUILT)\n"
        "app.PIPELINE.answer('How can I test mean reversion without look-ahead bias?')\n"
        "app.PIPELINE.answer('How do Donchian channels define a breakout?')\n"
        "print(before == [m for m in BUILT if m[1] == 'cuda'], sorted(m for m in BUILT if m[1] == 'cpu'))"
    )
    out = _run(body, TAU + 0.1)
    assert _last(out) == "True [('classifier', 'cpu'), ('retriever', 'cpu')]"


def test_cpu_fallback_failure_still_uses_the_keyword_fallback():
    body = (
        "def broken(cfg, device='cpu'):\n"
        "    BUILT.append(('retriever', device))\n"
        "    if device == 'cpu':\n"
        "        raise RuntimeError('model files missing')\n"
        "    return lambda q, k: [hit(SCORE)]\n"
        "llm.make_retriever = broken\n"
        "r = app.PIPELINE.answer('How can I test mean reversion without look-ahead bias?')\n"
        "print(r.mode, r.reason, r.tau)"
    )
    out = _run(body, TAU + 0.1)
    assert _last(out) == "extractive gpu_quota None"  # keyword fallback (tau None), still labelled as quota
    assert "model files missing" not in out.stderr  # exception messages are never logged


@pytest.mark.slow
def test_dev_unanswerables_refused_by_the_cpu_fallback_match_the_main_pipeline():
    """Real models on CPU: the fallback refuses exactly the dev questions the τ pipeline refuses (dev set only)."""
    code = (
        "import sys, json, yaml; sys.path.insert(0, 'app')\n"
        "from tradelens import ask, llm\n"
        "from tradelens.config import load_config\n"
        "cfg = load_config()\n"
        "main = ask.Pipeline(cfg, llm.make_classifier(cfg)[0], llm.make_retriever(cfg), generate=None)\n"
        "Quota = type('ZeroGPUQuotaExceeded', (Exception,), {})\n"
        "def gpu_classifier(cfg, device='cpu'):\n"
        "    def classify(q): raise Quota('quota')\n"
        "    return classify, 'gpu'\n"
        "real_classifier = llm.make_classifier\n"
        "llm.make_classifier = lambda cfg, device='cpu': gpu_classifier(cfg) if device == 'cuda' "
        "else real_classifier(cfg, device)\n"
        "real_retriever = llm.make_retriever\n"
        "llm.make_retriever = lambda cfg, device='cpu': real_retriever(cfg, 'cpu')\n"
        "llm.make_generate = lambda *a, **k: None\n"
        "import app\n"
        "qs = yaml.safe_load(open('eval/rag_dev.yaml'))['questions']\n"
        "a = {q['id']: main.answer(q['question']).mode == 'refused' for q in qs}\n"
        "b = {q['id']: app.PIPELINE.answer(q['question']).mode == 'refused' for q in qs}\n"
        "print(json.dumps([a, b]))"
    )
    env = dict(os.environ, TRADELENS_LLM_BACKEND="gpu", GRADIO_ANALYTICS_ENABLED="False")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-2000:]
    import json

    main, fallback = json.loads(out.stdout.strip().splitlines()[-1])
    assert fallback == main
    dev = yaml.safe_load((REPO / "eval/rag_dev.yaml").read_text(encoding="utf-8"))["questions"]
    unanswerable = [q["id"] for q in dev if not q["answerable"]]
    assert sum(fallback[i] for i in unanswerable) >= 5  # the GPU path refuses 5 of 7 on dev
