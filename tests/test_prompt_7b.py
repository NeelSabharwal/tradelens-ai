"""Qwen2.5-7B plain-prompt classifier baseline (owner, 8 Dec 2026, "Updated bundle"): an extra comparison only.

- Same prompt (`PromptClassifier`) and shots as B4 (val: 0 and 1 shot per class; the one-time test run: zero-shot,
  as the 1.5B B4 row there), run through local Ollama (`qwen2.5:7b-instruct`, greedy, seed 42), €0.
- Target 2 stays as written: the 7B row is named "CMP B4 …", and `targets._baseline_comparison` ignores CMP rows.
- Val results go to their own table (`artifacts/intents/prompt7b_val.*`), so the B0–B4 table is untouched.
- In the one-time test run, Ollama being unreachable skips the row with a recorded reason; it never fails the run.
No network in CI: Ollama is faked.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tradelens import intent_models as im
from tradelens import targets
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()


def test_config_names_the_7b_comparison():
    assert CFG["classifier"]["compare_prompt_ollama"] == ["qwen2.5:7b-instruct"]


def test_ollama_generate_is_greedy_and_uses_the_b4_token_budget(monkeypatch):
    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "  mean_reversion \n"}}

    def post(url, json, timeout):
        calls.append((url, json))
        return Response()

    import requests

    monkeypatch.setattr(requests, "post", post)
    generate = im.ollama_generate_fn("qwen2.5:7b-instruct", CFG)
    assert generate("PROMPT") == "mean_reversion"
    url, body = calls[0]
    assert url.startswith("http://127.0.0.1:11434/")
    assert body["model"] == "qwen2.5:7b-instruct" and body["stream"] is False
    assert body["messages"] == [{"role": "user", "content": "PROMPT"}]
    options = body["options"]
    assert options["temperature"] == 0 and options["seed"] == 42
    assert options["num_predict"] == CFG["classifier"]["prompt_max_new_tokens"]


def test_same_prompt_as_b4():
    clf = im.PromptClassifier(lambda p: "momentum_trend", CFG)
    assert clf.build_prompt("q").startswith("Classify the question. Reply with exactly one class name.")


def test_cmp_rows_never_count_as_baselines_for_target_2():
    payload = {
        "table": [
            {"model": "B2", "t2_macro_f1": 0.70},
            {"model": "CMP B4 ollama:qwen2.5:7b-instruct", "t2_macro_f1": 0.99},
            {"model": "FT 42", "t2_macro_f1": 0.80},
        ],
    }
    value = targets._baseline_comparison(payload)
    assert value["best_baseline_t2_macro_f1"] == pytest.approx(0.70)


def test_val_script_writes_its_own_table_and_reads_no_sealed_file():
    src = (REPO / "scripts/run_prompt_7b_val.py").read_text(encoding="utf-8")
    assert "ollama_generate_fn" in src and "PromptClassifier" in src and "prompt7b_val" in src
    for sealed in ("rag_test", "hard", "outsider", "redteam", '"test"'):
        assert sealed not in src, sealed


def test_test_run_adds_the_7b_row_as_a_comparison_and_skips_cleanly():
    src = (REPO / "scripts/run_test_eval.py").read_text(encoding="utf-8")
    assert "compare_prompt_ollama" in src and 'f"CMP B4 ollama:' in src
    assert "compare_prompt_skipped" in src


def test_recorded_val_table_exists_with_both_shot_settings():
    import json

    data = json.loads((REPO / "artifacts/intents/prompt7b_val.json").read_text(encoding="utf-8"))
    rows = data["rows"] if isinstance(data, dict) and "rows" in data else data
    shots = sorted(row["shots_per_class"] for row in rows)
    assert shots == [0, 1]
    for row in rows:
        assert row["model"] == "CMP B4" and row["prompt_model"] == "ollama:qwen2.5:7b-instruct"
        assert row["split"] == "val" and 0 <= row["macro_f1"] <= 1
